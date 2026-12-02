// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `catalog_config` under test.

use super::*;
use roundhouse_core::metrics::{Correlary, PricedBasis};

const SAMPLE: &str = r#"{
  "providers": {
    "anthropic": {
      "base_url": "https://api.anthropic.test/v1",
      "routes": { "messages": "/messages" },
      "auth": { "env": "ANTHROPIC_API_KEY" }
    }
  },
  "models": [
    {
      "provider": "anthropic",
      "model": "claude-sonnet",
      "wire_protocol": "anthropic_messages",
      "cache_model": { "kind": "deterministic", "ttl_ms": 300000 },
      "pricing": {
        "input_per_mtok_usd": 3.0,
        "cached_input_per_mtok_usd": 0.3,
        "cache_write_per_mtok_usd": 3.75,
        "output_per_mtok_usd": 15.0
      },
      "quality_prior": 0.62,
      "base_ttft_ms": 350.0,
      "ttft_ms_per_uncached_token": 0.002
    }
  ],
  "correlaries": [
    {
      "local_model": "llama",
      "provider": "anthropic",
      "model": "claude-sonnet",
      "note": "within 2 points on our internal eval"
    }
  ],
  "local_quality": { "llama": 0.62 },
  "capability_band": 0.05
}"#;

#[test]
fn a_catalog_configures_the_router_and_the_dashboard_from_one_rate_card() {
    let config = CatalogConfig::from_json(SAMPLE, "test").unwrap();
    let catalog = config.catalog();
    assert_eq!(catalog.models().len(), 1);

    let metrics = config.metrics_config();
    let reference = &metrics.pricing.references()[0];
    assert_eq!(
        reference.pricing,
        catalog.models()[0].pricing,
        "the price the dashboard reports must be the price the router chose on"
    );
    assert_eq!(metrics.pricing.capability_band(), 0.05);
}

#[test]
fn a_declared_correlary_survives_into_the_metrics_config() {
    let config = CatalogConfig::from_json(SAMPLE, "test").unwrap();
    let metrics = config.metrics_config();

    let correlary = metrics
        .pricing
        .resolve("llama", 0.62, None, &HashMap::new(), None);
    assert_eq!(correlary.reference().unwrap().model, "claude-sonnet");
    match &correlary {
        Correlary::Priced {
            basis: PricedBasis::Declared { note },
            ..
        } => assert!(note.contains("internal eval"), "the note is shown verbatim"),
        other => panic!("expected a declared basis, got {other:?}"),
    }
}

#[test]
fn optional_fields_fall_back_to_documented_defaults() {
    let minimal = r#"{
      "models": [{
        "provider": "openai",
        "model": "gpt",
        "wire_protocol": "openai_chat_completions",
        "cache_model": {
          "kind": "inactivity_decay",
          "half_life_ms": 300000,
          "max_ttl_ms": 3600000,
          "min_prefix_tokens": 1024
        },
        "pricing": {
          "input_per_mtok_usd": 1.0,
          "cached_input_per_mtok_usd": 0.1,
          "cache_write_per_mtok_usd": 0.0,
          "output_per_mtok_usd": 4.0
        },
        "quality_prior": 0.7,
        "base_ttft_ms": 300.0,
        "ttft_ms_per_uncached_token": 0.001
      }]
    }"#;
    let config = CatalogConfig::from_json(minimal, "test").unwrap();
    assert!(config.correlaries.is_empty());
    assert_eq!(config.capability_band, DEFAULT_CAPABILITY_BAND);
    assert_eq!(config.default_local_quality, 0.5);
}

/// One entry, parameterized on the four fields the cache-write guard reads.
///
/// The provider is a parameter because the guard is scoped by dialect and
/// not by branding: the same Claude model is reachable as `anthropic` and
/// through a gateway under any name an operator picks, and a check keyed on
/// the name would pass the gateway spelling.
fn one_cached_entry(
    provider: &str,
    wire_protocol: &str,
    ttl_ms: u64,
    input: f64,
    cache_write: f64,
) -> String {
    format!(
        r#"{{
          "providers": {{ "{provider}": {{
            "base_url": "https://gateway.test/v1",
            "routes": {{ "messages": "/messages", "responses": "/responses" }},
            "auth": {{ "env": "GATEWAY_KEY" }}
          }} }},
          "models": [{{
            "provider": "{provider}",
            "model": "claude-sonnet",
            "wire_protocol": "{wire_protocol}",
            "cache_model": {{ "kind": "deterministic", "ttl_ms": {ttl_ms} }},
            "pricing": {{
              "input_per_mtok_usd": {input},
              "cached_input_per_mtok_usd": 0.3,
              "cache_write_per_mtok_usd": {cache_write},
              "output_per_mtok_usd": 15.0
            }},
            "quality_prior": 0.62,
            "base_ttft_ms": 350.0,
            "ttft_ms_per_uncached_token": 0.002
          }}]
        }}"#
    )
}

/// An hour-long entry priced as if it were a five-minute one is refused.
///
/// The provider bills a one-hour write at twice the input rate and a
/// five-minute write at 1.25 times. Both numbers come from the same field,
/// so an entry that asks for the hour and carries the cheaper rate
/// under-reports the cost of every write it makes — and the dashboard
/// publishes the difference as a saving.
#[test]
fn a_one_hour_cache_model_requires_the_one_hour_write_rate() {
    let error = CatalogConfig::from_json(
        &one_cached_entry("anthropic", "anthropic_messages", 3_600_000, 3.0, 3.75),
        "test",
    )
    .expect_err("3.75 is the five-minute rate on a three-dollar input");
    assert!(
        matches!(&error, CatalogError::OneHourWriteRate { declared, required, .. }
            if *declared == 3.75 && *required == 6.0),
        "{error}"
    );
    // The number to write, not just the diagnosis: an operator holding this
    // in a boot log is deciding what to put in the file.
    assert!(error.to_string().contains('6'), "{error}");

    // CONTROL 1: the same entry at twice input loads. One field different,
    // so the refusal is about the rate and not about the hour.
    CatalogConfig::from_json(
        &one_cached_entry("anthropic", "anthropic_messages", 3_600_000, 3.0, 6.0),
        "test",
    )
    .expect("twice the input rate is what an hour costs");

    // CONTROL 2: the five-minute entry with the same 3.75 the refusal
    // above rejected. The guard is about the hour, not about the ratio.
    CatalogConfig::from_json(
        &one_cached_entry("anthropic", "anthropic_messages", 300_000, 3.0, 3.75),
        "test",
    )
    .expect("a five-minute write is priced at 1.25 times and is not this check's business");

    // CONTROL 3: the all-zero placeholder every example and the offline
    // stub ship. Zero is twice zero, so a catalog nobody has priced yet
    // still loads — this is what keeps `catalog.example.json` valid.
    CatalogConfig::from_json(
        &one_cached_entry("anthropic", "anthropic_messages", 3_600_000, 0.0, 0.0),
        "test",
    )
    .expect("an unpriced placeholder catalog must still load");
}

/// The guard follows the dialect, so a gateway cannot spell its way out.
///
/// `openrouter-messages` is the second definition the shipped example
/// demonstrates: one provider name, someone else's model, the same wire. A
/// check keyed on `provider == "anthropic"` would let exactly this entry
/// declare an hour at the cheaper rate.
#[test]
fn the_write_rate_guard_follows_the_dialect_rather_than_the_provider_name() {
    let error = CatalogConfig::from_json(
        &one_cached_entry(
            "openrouter-messages",
            "anthropic_messages",
            3_600_000,
            3.0,
            3.75,
        ),
        "test",
    )
    .expect_err("the dialect decides, not the name above it");
    assert!(
        matches!(&error, CatalogError::OneHourWriteRate { model, .. }
            if model.starts_with("openrouter-messages/")),
        "{error}"
    );
}

/// **CONTROL.** Other dialects are untouched by this rung.
///
/// A `deterministic` hour on a Responses entry places no `cache_control`
/// marker anywhere — that vocabulary is this one dialect's — so pricing it
/// against Anthropic's multiplier would refuse a catalog for a rule its
/// provider never published.
#[test]
fn a_non_messages_dialect_is_not_held_to_the_one_hour_write_rate() {
    CatalogConfig::from_json(
        &one_cached_entry("openrouter", "openai_responses", 3_600_000, 3.0, 3.75),
        "test",
    )
    .expect("another dialect's write pricing is not this check's to assert");
}

/// **CORRECTNESS (fleet-redis-2).** Anthropic's wire has exactly two cache
/// lifetimes: the five-minute default and an explicit one-hour marker. A
/// `deterministic` entry at any other TTL passed this boundary today,
/// `body()` fell silently back to the five-minute default (no `ttl` field at
/// all), and the ledger kept modelling the target as warm for the number the
/// catalog declared -- pricing a cache hit the wire was never asked to grant.
#[test]
fn a_deterministic_ttl_the_wire_has_no_spelling_for_is_refused() {
    let error = CatalogConfig::from_json(
        &one_cached_entry("anthropic", "anthropic_messages", 600_000, 3.0, 3.75),
        "test",
    )
    .expect_err(
        "600000ms is neither Anthropic's five-minute default nor its one-hour marker, \
         so the wire can never honor it",
    );
    assert!(
        matches!(&error, CatalogError::UnsupportedCacheLifetime { ttl_ms, .. } if *ttl_ms == 600_000),
        "{error}"
    );

    // CONTROL: the guard follows the dialect, not the provider name -- a
    // gateway entry speaking `anthropic_messages` under any name is held to
    // the same rule the write-rate guard above is.
    let error = CatalogConfig::from_json(
        &one_cached_entry(
            "openrouter-messages",
            "anthropic_messages",
            600_000,
            3.0,
            3.75,
        ),
        "test",
    )
    .expect_err("the dialect decides, not the name above it");
    assert!(
        matches!(&error, CatalogError::UnsupportedCacheLifetime { model, .. }
            if model.starts_with("openrouter-messages/")),
        "{error}"
    );

    // CONTROL: another dialect's own TTL semantics are not this check's
    // business -- an `openai_responses` entry has no `cache_control`
    // vocabulary to be held to at all.
    CatalogConfig::from_json(
        &one_cached_entry("openrouter", "openai_responses", 600_000, 3.0, 3.75),
        "test",
    )
    .expect("a non-Messages dialect may declare whatever TTL its own cache model means");
}

/// One entry with an `inactivity_decay` cache model, parameterized on the
/// dialect and the decay ceiling, so a refusal below is unambiguously about
/// the ceiling and not about an unrelated field.
fn one_decayed_entry(wire_protocol: &str, max_ttl_ms: u64) -> String {
    format!(
        r#"{{
          "providers": {{ "anthropic": {{
            "base_url": "https://gateway.test/v1",
            "routes": {{ "messages": "/messages", "responses": "/responses" }},
            "auth": {{ "env": "GATEWAY_KEY" }}
          }} }},
          "models": [{{
            "provider": "anthropic",
            "model": "claude-sonnet",
            "wire_protocol": "{wire_protocol}",
            "cache_model": {{
              "kind": "inactivity_decay",
              "half_life_ms": 300000,
              "max_ttl_ms": {max_ttl_ms},
              "min_prefix_tokens": 1024
            }},
            "pricing": {{
              "input_per_mtok_usd": 3.0,
              "cached_input_per_mtok_usd": 0.3,
              "cache_write_per_mtok_usd": 3.75,
              "output_per_mtok_usd": 15.0
            }},
            "quality_prior": 0.62,
            "base_ttft_ms": 350.0,
            "ttft_ms_per_uncached_token": 0.002
          }}]
        }}"#
    )
}

/// **CORRECTNESS.** Anthropic's Messages cache is deterministic, not
/// automatic: past the wire's own silent five-minute default, its only
/// lever is the explicit `1h` marker, not a decay curve. Without this
/// boundary, an `inactivity_decay` entry modelling retention past that
/// default would resolve to `CacheLifetime::Default` the same as a
/// well-behaved one, and the ledger would keep predicting a hit for a
/// stretch no marker ever asked the provider to hold.
#[test]
fn an_automatic_cache_retained_past_the_wire_default_is_refused_on_messages() {
    let error =
        CatalogConfig::from_json(&one_decayed_entry("anthropic_messages", 3_600_000), "test")
            .expect_err(
                "a one-hour decay ceiling models retention the wire's undeclared five-minute \
         default never grants",
            );
    assert!(
        matches!(&error, CatalogError::UndeclaredCacheDecay { max_ttl_ms, default_ttl_ms, .. }
            if *max_ttl_ms == 3_600_000 && *default_ttl_ms == 300_000),
        "{error}"
    );

    // CONTROL: a ceiling at or under the wire's own undeclared default is
    // close enough to that schedule to price -- this is the shape every
    // catalog example ships when a dialect other than Messages is used.
    CatalogConfig::from_json(&one_decayed_entry("anthropic_messages", 300_000), "test")
        .expect("a decay ceiling at or under the wire's own default is not this guard's business");

    // CONTROL: another dialect's automatic cache is not held to a
    // deterministic rule -- it has no `cache_control` vocabulary at all.
    CatalogConfig::from_json(&one_decayed_entry("openai_responses", 3_600_000), "test")
        .expect("a non-Messages dialect's automatic cache is not this guard's business");
}

/// One entry, parameterized on its dialect and on the `message_layout` line
/// (empty for none), so a refusal below is about the layout alone.
fn one_laid_out_entry(wire_protocol: &str, layout_line: &str) -> String {
    format!(
        r#"{{
          "providers": {{ "tokenhub": {{
            "base_url": "https://gateway.test/v1",
            "routes": {{
              "messages": "/messages",
              "responses": "/responses",
              "chat_completions": "/chat/completions"
            }},
            "auth": {{ "env": "GATEWAY_KEY" }}
          }} }},
          "models": [{{
            "provider": "tokenhub",
            "model": "hy4-flash",
            "wire_protocol": "{wire_protocol}",
            {layout_line}
            "cache_model": {{ "kind": "deterministic", "ttl_ms": 300000 }},
            "pricing": {{
              "input_per_mtok_usd": 1.0,
              "cached_input_per_mtok_usd": 0.1,
              "cache_write_per_mtok_usd": 1.25,
              "output_per_mtok_usd": 4.0
            }},
            "quality_prior": 0.6,
            "base_ttft_ms": 350.0,
            "ttft_ms_per_uncached_token": 0.002
          }}]
        }}"#
    )
}

#[test]
fn a_messages_entry_may_ask_for_the_per_role_layout_and_defaults_to_single() {
    let config = CatalogConfig::from_json(
        &one_laid_out_entry("anthropic_messages", r#""message_layout": "per_role","#),
        "test",
    )
    .expect("the Messages client reads the layout");
    assert_eq!(
        config.catalog().models()[0].message_layout,
        MessageLayout::PerRole
    );

    let config = CatalogConfig::from_json(&one_laid_out_entry("anthropic_messages", ""), "test")
        .expect("absent is the default");
    assert_eq!(
        config.catalog().models()[0].message_layout,
        MessageLayout::Single,
        "absent must mean the layout validated against Anthropic's own endpoint"
    );
}

/// **A setting that silently does nothing is refused.** Only the Messages
/// client reads `message_layout`; on any other dialect `per_role` would load,
/// change nothing, and leave an operator believing the cache fix was on.
#[test]
fn the_per_role_layout_on_a_dialect_that_ignores_it_is_refused() {
    for dialect in ["openai_responses", "openai_chat_completions"] {
        let error = CatalogConfig::from_json(
            &one_laid_out_entry(dialect, r#""message_layout": "per_role","#),
            "test",
        )
        .expect_err(&format!("`per_role` does nothing on {dialect}"));
        assert!(
            matches!(&error, CatalogError::MessageLayoutIgnored { model, wire_protocol, .. }
                if model == "tokenhub/hy4-flash" && *wire_protocol == dialect),
            "{error}"
        );

        // CONTROL: the same entry saying `single`, or nothing, loads.
        CatalogConfig::from_json(
            &one_laid_out_entry(dialect, r#""message_layout": "single","#),
            "test",
        )
        .expect("`single` is what every dialect already does");
        CatalogConfig::from_json(&one_laid_out_entry(dialect, ""), "test")
            .expect("absent is `single`");
    }
}

#[test]
fn a_messages_entry_may_ask_for_the_tool_blocks_layout() {
    let config = CatalogConfig::from_json(
        &one_laid_out_entry("anthropic_messages", r#""message_layout": "tool_blocks","#),
        "test",
    )
    .expect("the Messages client reads the layout");
    assert_eq!(
        config.catalog().models()[0].message_layout,
        MessageLayout::ToolBlocks
    );
}

/// The same refusal as for `per_role`: only the Messages client sends tool
/// blocks, so `tool_blocks` elsewhere would load and change nothing.
#[test]
fn the_tool_blocks_layout_on_a_dialect_that_ignores_it_is_refused() {
    for dialect in ["openai_responses", "openai_chat_completions"] {
        let error = CatalogConfig::from_json(
            &one_laid_out_entry(dialect, r#""message_layout": "tool_blocks","#),
            "test",
        )
        .expect_err(&format!("`tool_blocks` does nothing on {dialect}"));
        assert!(
            matches!(&error, CatalogError::MessageLayoutIgnored { model, wire_protocol, .. }
                if model == "tokenhub/hy4-flash" && *wire_protocol == dialect),
            "{error}"
        );
        assert!(
            error.to_string().contains("tool_blocks"),
            "the refusal names the layout the file set: {error}"
        );
    }
}

/// One minimal entry, parameterized on whatever local section is under
/// test, so a refusal below is unambiguously about the local numbers.
fn with_local_section(local: &str) -> String {
    format!(
        r#"{{
          "models": [{{
            "provider": "openai",
            "model": "gpt",
            "wire_protocol": "openai_responses",
            "cache_model": {{ "kind": "deterministic", "ttl_ms": 300000 }},
            "pricing": {{
              "input_per_mtok_usd": 1.0,
              "cached_input_per_mtok_usd": 0.1,
              "cache_write_per_mtok_usd": 0.0,
              "output_per_mtok_usd": 4.0
            }},
            "quality_prior": 0.7,
            "base_ttft_ms": 300.0,
            "ttft_ms_per_uncached_token": 0.001
          }}]{local}
        }}"#
    )
}

/// **CONTROL.** A file that says nothing about local latency leaves the
/// engine exactly where it was.
///
/// Asserted against `EngineConfig::default` rather than against `60.0`:
/// the claim is that the two agree, and a literal here would pass on the
/// day they stopped agreeing — which is the only way this field can change
/// a deployment's quotes without anyone editing a file.
#[test]
fn a_catalog_with_no_local_section_quotes_the_engine_defaults() {
    let config = CatalogConfig::from_json(&with_local_section(""), "test").unwrap();
    assert_eq!(
        config.local_base_ttft_ms,
        EngineConfig::default().local_base_ttft_ms,
    );
    assert_eq!(
        config.local_ttft_ms_per_prefill_token, 0.0,
        "an unmeasured slope must quote flat rather than guess"
    );

    let engine = engine_config(Some(&config));
    assert_eq!(
        engine.local_base_ttft_ms,
        EngineConfig::default().local_base_ttft_ms
    );
    assert_eq!(engine.local_ttft_ms_per_prefill_token, 0.0);
}

/// **CONTROL.** No catalog at all is the offline-stub deployment, and it
/// runs on the same documented defaults.
#[test]
fn no_catalog_leaves_every_engine_number_at_its_default() {
    let engine = engine_config(None);
    assert_eq!(
        engine.local_base_ttft_ms,
        EngineConfig::default().local_base_ttft_ms
    );
    assert_eq!(engine.local_ttft_ms_per_prefill_token, 0.0);
}

/// The measured numbers reach the engine config, which is the whole point
/// of the field existing.
#[test]
fn a_measured_local_curve_reaches_the_engine_config() {
    let config = CatalogConfig::from_json(
        &with_local_section(
            r#",
          "local_base_ttft_ms": 90.0,
          "local_ttft_ms_per_prefill_token": 0.25"#,
        ),
        "test",
    )
    .unwrap();

    let engine = engine_config(Some(&config));
    assert_eq!(
        engine.local_base_ttft_ms, 90.0,
        "the deployment's measured floor, not the built-in one"
    );
    assert_eq!(
        engine.local_ttft_ms_per_prefill_token, 0.25,
        "the deployment's measured prefill rate, 1000 / tokens_per_second"
    );
}

/// **The residency call's own bound is the catalog's to set.** C3, ruled
/// 2026-09-28: a turn with a hosted target to fall back to waits this long for
/// the fleet and then routes without a local quote.
#[test]
fn the_catalogs_fleet_quote_deadline_reaches_the_engine_config() {
    let config = CatalogConfig::from_json(
        &with_local_section(
            r#",
          "fleet_quote_deadline_ms": 250"#,
        ),
        "test",
    )
    .unwrap();
    assert_eq!(config.fleet_quote_deadline_ms, 250);
    assert_eq!(
        engine_config(Some(&config)).fleet_quote_deadline_ms,
        250,
        "the deployment's bound, not the built-in one"
    );
}

/// **CONTROL.** A catalog that says nothing about the bound, and no catalog at
/// all, both run on the engine's documented 500 ms.
#[test]
fn an_unset_fleet_quote_deadline_is_the_engine_default_of_500_ms() {
    assert_eq!(EngineConfig::default().fleet_quote_deadline_ms, 500);
    let config = CatalogConfig::from_json(&with_local_section(""), "test").unwrap();
    assert_eq!(
        engine_config(Some(&config)).fleet_quote_deadline_ms,
        EngineConfig::default().fleet_quote_deadline_ms
    );
    assert_eq!(
        engine_config(None).fleet_quote_deadline_ms,
        EngineConfig::default().fleet_quote_deadline_ms
    );
}

/// **A zero bound is refused at load.** Zero does not mean "no bound": it
/// abandons the residency call before the fleet can answer, so every turn that
/// could fail open drops its local candidate as `fleet_timeout` while the fleet
/// is healthy, and a local deployment quietly sends its traffic to hosted
/// models. The error has to say that, or the operator reads it as pedantry.
#[test]
fn a_zero_fleet_quote_deadline_is_refused_at_load() {
    let error = CatalogConfig::from_json(
        &with_local_section(
            r#",
          "fleet_quote_deadline_ms": 0"#,
        ),
        "test",
    )
    .expect_err("a zero bound drops every local candidate");
    assert!(
        matches!(&error, CatalogError::InvalidValue { field, .. }
            if *field == "fleet_quote_deadline_ms"),
        "{error}"
    );
    assert!(
        error.to_string().contains("fleet_timeout"),
        "the refusal must say what zero would do: {error}"
    );

    // CONTROL: the smallest positive bound loads, so the refusal is about
    // zero and not about the field being set.
    let config = CatalogConfig::from_json(
        &with_local_section(
            r#",
          "fleet_quote_deadline_ms": 1"#,
        ),
        "test",
    )
    .expect("a one-millisecond bound is short, and sayable");
    assert_eq!(config.fleet_quote_deadline_ms, 1);
}

/// A misspelled bound is refused rather than loaded at the default, for the
/// reason the local-latency keys are.
#[test]
fn a_misspelled_fleet_quote_deadline_key_is_refused() {
    let err = CatalogConfig::from_json(
        &with_local_section(
            r#",
          "fleet_quote_deadine_ms": 250"#,
        ),
        "test",
    )
    .unwrap_err();
    assert!(matches!(err, CatalogError::Parse { .. }), "{err}");
}

/// **A local capacity price loads and reaches both readers.** The router
/// quotes local turns at it and the dashboard
/// reports local spend at it, so the engine config and the metrics config must
/// carry the one value the file wrote.
#[test]
fn a_local_capacity_price_reaches_the_engine_and_the_dashboard() {
    let config = CatalogConfig::from_json(
        &with_local_section(
            r#",
          "local_capacity_price": {
            "input_per_mtok_usd": 0.4,
            "output_per_mtok_usd": 1.6
          }"#,
        ),
        "test",
    )
    .expect("a local capacity price is sayable");
    let price = LocalCapacityPrice {
        input_per_mtok_usd: 0.4,
        output_per_mtok_usd: 1.6,
    };
    assert_eq!(config.local_capacity_price, Some(price));
    assert_eq!(
        engine_config(Some(&config)).local_capacity_price,
        Some(price),
        "the router must quote local at the file's price"
    );
    assert_eq!(
        config.metrics_config().local_capacity_price,
        Some(price),
        "the dashboard must report local spend at the price the router quoted"
    );
}

/// **CONTROL.** Absent means unpriced, on every path: the catalog, the engine,
/// the dashboard, and the no-catalog deployment.
#[test]
fn an_absent_local_capacity_price_leaves_local_unpriced() {
    let config = CatalogConfig::from_json(&with_local_section(""), "test").unwrap();
    assert_eq!(config.local_capacity_price, None);
    assert_eq!(engine_config(Some(&config)).local_capacity_price, None);
    assert_eq!(config.metrics_config().local_capacity_price, None);
    assert_eq!(engine_config(None).local_capacity_price, None);
}

/// **A negative capacity rate is refused at load**, for the reason a negative
/// hosted rate is: it quotes local as paying us to serve, so the router sends
/// it everything and the dashboard reports the payment as a saving.
#[test]
fn a_negative_local_capacity_rate_is_refused_at_load() {
    for (field, section) in [
        (
            "local_capacity_price.input_per_mtok_usd",
            r#","local_capacity_price": { "input_per_mtok_usd": -0.1, "output_per_mtok_usd": 1.0 }"#,
        ),
        (
            "local_capacity_price.output_per_mtok_usd",
            r#","local_capacity_price": { "input_per_mtok_usd": 0.1, "output_per_mtok_usd": -1.0 }"#,
        ),
    ] {
        let error = CatalogConfig::from_json(&with_local_section(section), "test")
            .expect_err("a negative capacity rate makes local look cheaper than free");
        assert!(
            matches!(&error, CatalogError::InvalidValue { field: named, .. }
                if *named == field),
            "{field}: {error}"
        );
    }

    // CONTROL: zero is a price an operator may write, so the refusal above is
    // about the sign and not about the section being present.
    let config = CatalogConfig::from_json(
        &with_local_section(
            r#","local_capacity_price": { "input_per_mtok_usd": 0.0, "output_per_mtok_usd": 0.0 }"#,
        ),
        "test",
    )
    .expect("a zero capacity price is sayable");
    assert!(config.local_capacity_price.is_some());
}

/// **A non-finite capacity rate never loads.** JSON has no `NaN` or infinity
/// literal and `serde_json` refuses a number it cannot represent as `f64`, so
/// the refusal happens at parse -- the reason `validate` carries no finiteness
/// guard. This pins that rationale for the new field: if the parser ever began
/// accepting `1e400` as infinity, this is what goes red.
#[test]
fn a_non_finite_local_capacity_rate_is_refused_at_parse() {
    let error = CatalogConfig::from_json(
        &with_local_section(
            r#","local_capacity_price": { "input_per_mtok_usd": 1e400, "output_per_mtok_usd": 1.0 }"#,
        ),
        "test",
    )
    .expect_err("an infinite rate is not a price");
    assert!(
        matches!(error, CatalogError::Parse { .. }) && error.to_string().contains("out of range"),
        "the parser must refuse the number itself, not the field: {error}"
    );
}

/// **An unknown key inside the price is refused**, not loaded and dropped. The
/// likeliest one is a cache rate copied from a hosted entry: local has none,
/// and a file that wrote one believes a number is in effect that is not.
#[test]
fn an_unknown_key_inside_the_local_capacity_price_is_refused() {
    let error = CatalogConfig::from_json(
        &with_local_section(
            r#","local_capacity_price": {
                "input_per_mtok_usd": 0.4,
                "output_per_mtok_usd": 1.6,
                "cached_input_per_mtok_usd": 0.04
            }"#,
        ),
        "test",
    )
    .expect_err("local capacity has no cache rate");
    assert!(
        matches!(error, CatalogError::Parse { .. })
            && error.to_string().contains("cached_input_per_mtok_usd"),
        "the refusal must name the inner key: {error}"
    );
}

/// **The router's capability gate and the dashboard's read one local prior.**
/// The dashboard prices the local model at the catalog's `local_quality` entry,
/// or its `default_local_quality` when the model has none. A router left at the
/// built-in prior would admit local under a `min_quality` policy the catalog
/// was written to keep it out of, while the dashboard priced it as the weaker
/// model the file declared.
#[test]
fn the_catalogs_local_quality_prior_reaches_the_engine_config() {
    let local_model = EngineConfig::default().local_model;

    let declared = CatalogConfig::from_json(
        &with_local_section(&format!(
            r#",
          "local_quality": {{ "{local_model}": 0.3 }}"#
        )),
        "test",
    )
    .unwrap();
    assert_eq!(
        engine_config(Some(&declared)).local_quality_prior,
        0.3,
        "the prior the catalog declares for the engine's own local model"
    );

    let defaulted = CatalogConfig::from_json(
        &with_local_section(
            r#",
          "local_quality": { "some_other_model": 0.9 },
          "default_local_quality": 0.45"#,
        ),
        "test",
    )
    .unwrap();
    assert_eq!(
        engine_config(Some(&defaulted)).local_quality_prior,
        0.45,
        "a model the catalog names no prior for takes the catalog's default, \
         the same fallback the dashboard applies"
    );

    // The control: no catalog keeps the built-in prior.
    assert_eq!(
        engine_config(None).local_quality_prior,
        EngineConfig::default().local_quality_prior
    );
}

/// A misspelled local-latency key is silently ignored without
/// `deny_unknown_fields`, which loads the slope at its default `0.0` and
/// quotes every local worker flat with nothing in the file to say why -- the
/// same defect class round 3 closed for the classify config (8b73291).
#[test]
fn a_misspelled_local_latency_key_is_refused_rather_than_silently_defaulted() {
    let err = CatalogConfig::from_json(
        &with_local_section(
            r#",
          "local_ttft_ms_per_prefil_token": 2.0"#,
        ),
        "test",
    )
    .unwrap_err();
    assert!(
        matches!(err, CatalogError::Parse { .. }),
        "a misspelled key must fail to load, not load with the slope at zero: {err}"
    );
}

/// **CONTROL, not a defect.** Every field `FrontierModelSpec`,
/// `ProviderPricing`, and `CacheModel` declare is required and carries no
/// `#[serde(default)]`, so a misspelled field name inside a `models[]` entry
/// is already refused as a missing field -- the same guarantee
/// `deny_unknown_fields` gives the fields above, reached by a different
/// mechanism and for a different reason: those fields default silently,
/// these do not.
#[test]
fn a_misspelled_entry_field_is_already_refused_as_a_missing_field() {
    let raw = r#"{
      "models": [{
        "provider": "openai",
        "model": "gpt",
        "wire_protocol": "openai_responses",
        "cach_model": { "kind": "deterministic", "ttl_ms": 300000 },
        "pricing": {
          "input_per_mtok_usd": 1.0,
          "cached_input_per_mtok_usd": 0.1,
          "cache_write_per_mtok_usd": 0.0,
          "output_per_mtok_usd": 4.0
        },
        "quality_prior": 0.7,
        "base_ttft_ms": 300.0,
        "ttft_ms_per_uncached_token": 0.001
      }]
    }"#;
    let err = CatalogConfig::from_json(raw, "test").unwrap_err();
    assert!(
        matches!(err, CatalogError::Parse { .. }),
        "`cache_model` has no default, so misspelling it must already fail to load: {err}"
    );
}

/// A negative latency is refused for the same reason a negative rate is.
///
/// A negative slope does not merely mis-quote: it makes a local worker look
/// *faster* the more it has to prefill, so the router hands a long cold
/// context to the one target no provider bill ever contradicts, and the
/// dashboard reports the miss as a saving.
#[test]
fn a_negative_local_latency_is_refused_at_load() {
    for (field, section) in [
        (
            "local_base_ttft_ms",
            r#","local_base_ttft_ms": -1.0"#.to_string(),
        ),
        (
            "local_ttft_ms_per_prefill_token",
            r#","local_ttft_ms_per_prefill_token": -0.25"#.to_string(),
        ),
    ] {
        let error = CatalogConfig::from_json(&with_local_section(&section), "test")
            .expect_err("a negative latency quotes a worker as faster for being colder");
        assert!(
            matches!(&error, CatalogError::InvalidValue { field: named, .. }
                if *named == field),
            "{field}: {error}"
        );
    }

    // CONTROL: zero is not negative, and it is the documented default for
    // the slope — so the refusal above is about the sign and not about the
    // field being set at all.
    CatalogConfig::from_json(
        &with_local_section(
            r#",
          "local_base_ttft_ms": 0.0,
          "local_ttft_ms_per_prefill_token": 0.0"#,
        ),
        "test",
    )
    .expect("a floor of zero and an unmeasured slope are both sayable");
}

#[test]
fn an_empty_catalog_is_refused_rather_than_started_with() {
    let error = CatalogConfig::from_json(r#"{ "models": [] }"#, "test").unwrap_err();
    assert!(matches!(error, CatalogError::Empty { .. }));
}

/// One entry, parameterized on the two fields the provider cross-checks
/// read, and nothing else — so a refusal below is unambiguously about the
/// provider and not about a price or a prior.
fn one_entry(providers: &str, provider: &str, wire_protocol: &str) -> String {
    format!(
        r#"{{
          "providers": {providers},
          "models": [{{
            "provider": "{provider}",
            "model": "flagship",
            "wire_protocol": "{wire_protocol}",
            "cache_model": {{ "kind": "deterministic", "ttl_ms": 300000 }},
            "pricing": {{
              "input_per_mtok_usd": 1.0,
              "cached_input_per_mtok_usd": 0.1,
              "cache_write_per_mtok_usd": 0.0,
              "output_per_mtok_usd": 4.0
            }},
            "quality_prior": 0.7,
            "base_ttft_ms": 300.0,
            "ttft_ms_per_uncached_token": 0.001
          }}]
        }}"#
    )
}

/// **P1/P2's boot cross-check, the config half.**
///
/// A `provider` string is what the client registry is keyed by, so an
/// entry naming one nothing defines is a routing decision with no transport
/// behind it. Refusing it here — at load, before a session exists — is what
/// makes `an_unknown_provider_is_refused_at_boot_not_at_first_dispatch`
/// true of the whole process rather than of one composition site.
#[test]
fn an_entry_naming_an_undefined_provider_is_refused_at_load() {
    let error =
        CatalogConfig::from_json(&one_entry("{}", "openrouter", "openai_responses"), "test")
            .expect_err("a provider nothing defines has no client to dispatch through");
    assert!(
        matches!(&error, CatalogError::UndefinedProvider { provider, .. }
            if provider == "openrouter"),
        "{error}"
    );
    // And the refusal points at the two ways out, because an operator
    // holding it is deciding between them.
    let message = error.to_string();
    assert!(
        message.contains("\"providers\"") && message.contains("openai"),
        "{message}"
    );

    // CONTROL 1: the same entry with the definition present validates, so
    // the refusal is about the missing definition and not about the name.
    CatalogConfig::from_json(
        &one_entry(
            r#"{ "openrouter": { "base_url": "https://openrouter.ai/api/v1",
                 "routes": { "responses": "/responses" },
                 "auth": { "env": "OPENROUTER_API_KEY" } } }"#,
            "openrouter",
            "openai_responses",
        ),
        "test",
    )
    .expect("a defined provider is routable");

    // CONTROL 2: the implicit `openai` provider still needs no section at
    // all. This is the backward-compatibility promise in executable form —
    // every catalog written before M10.1 is exactly this shape.
    CatalogConfig::from_json(&one_entry("{}", "openai", "openai_responses"), "test")
        .expect("the built-in provider needs no definition");
}

/// **Thermo-nuclear review G15, reachability half.** The boundary refuses
/// a `provider` naming nothing, and it refuses a provider missing a route
/// for its entry's dialect — but nothing here refuses a `providers` map
/// that explicitly redefines the key `openai`. That means the scenario
/// `an_explicit_openai_definition_says_it_is_taking_over_from_the_variables`
/// (in `main.rs`) exercises is one an operator can actually reach through
/// a parsed catalog file, not just through `frontier_clients` called
/// directly: nothing here stops them writing `"providers": {"openai":
/// {...}}` next to `ROUNDHOUSE_OPENAI_API_BASE` and getting no refusal, no
/// warning, and a silently shadowed variable.
#[test]
fn an_explicit_openai_provider_entry_validates_unremarked() {
    CatalogConfig::from_json(
        &one_entry(
            r#"{ "openai": { "base_url": "https://openai-relay.internal/v1",
                 "routes": { "responses": "/responses" },
                 "auth": { "env": "OPENAI_RELAY_KEY" } } }"#,
            "openai",
            "openai_responses",
        ),
        "test",
    )
    .expect(
        "the config boundary has no check that would refuse a `providers.openai` entry, \
         which is what makes the shadowing in `frontier_clients` reachable from a file an \
         operator actually writes rather than only from a hand-built HashMap",
    );
}

/// A definition that cannot carry one of its own entries.
///
/// The failure this prevents is quiet in the worst way: the provider
/// exists, the client is built, the request is serialized — and there is no
/// path to POST it to, so the entry is unroutable for reasons that look
/// like an outage at the far end.
#[test]
fn a_provider_with_no_route_for_its_entrys_dialect_is_refused_at_load() {
    let responses_only = r#"{ "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "routes": { "responses": "/responses" },
        "auth": { "env": "OPENROUTER_API_KEY" } } }"#;

    let error = CatalogConfig::from_json(
        &one_entry(responses_only, "openrouter", "anthropic_messages"),
        "test",
    )
    .expect_err("a dialect with no route has nowhere to be sent");
    assert!(
        matches!(
            &error,
            CatalogError::ProviderMissingRoute { dialect, field, .. }
                if *dialect == "anthropic_messages" && *field == "messages"
        ),
        "{error}"
    );
    // Named the way the file spells it, so the remedy is a field an
    // operator can find rather than a dialect they already wrote.
    assert!(error.to_string().contains("routes.messages"), "{error}");

    // CONTROL: the identical provider serving the identical entry over the
    // dialect it *did* declare. One field different, and it validates —
    // which is what makes the refusal above about the route rather than
    // about OpenRouter or about `anthropic_messages`.
    CatalogConfig::from_json(
        &one_entry(responses_only, "openrouter", "openai_responses"),
        "test",
    )
    .expect("the declared dialect is routable");
}

#[test]
fn a_malformed_catalog_names_the_file_it_could_not_parse() {
    let error = CatalogConfig::from_json("{ not json", "/etc/roundhouse.json").unwrap_err();
    assert!(error.to_string().contains("/etc/roundhouse.json"));
}

/// G17 (M10 review): the `catalog.example.json` `$comment` spends eleven
/// lines warning that a tilde-alias (`~deepseek/deepseek-v4-flash-latest`)
/// is a rolling pointer OpenRouter may re-point at any time, and that the
/// catalog "has no mechanism to re-resolve it later" — but `validate`
/// never inspects the shape of `spec.model` at all, so that discipline is
/// prose, not a check. This asserts the load refuses a tilde-alias id,
/// which is what "has no mechanism to re-resolve it later" has to mean if
/// the rule mattered enough to state.
///
/// **Refusal, provider-scoped.** The choice was between refuse, warn
/// and accept; refuse is what the three neighbouring identity checks already
/// do, and the scope is `openrouter` alone because `~` is a marker in that
/// provider's id vocabulary and nobody else's — see
/// [`ROLLING_ALIAS_PROVIDER`]. The controls below are what keep this from
/// becoming a blanket shape rule over every provider's ids.
#[test]
fn a_rolling_alias_is_named_at_load() {
    /// One entry, parameterized on the two fields this check reads. The
    /// definition below is named after whichever provider the entry claims,
    /// so a provider rename moves both halves together and the controls
    /// differ from the probe in exactly the string under test.
    fn one_model(provider: &str, model: &str) -> String {
        format!(
            r#"{{
              "providers": {{ "{provider}": {{
                "base_url": "https://openrouter.ai/api/v1",
                "routes": {{ "responses": "/responses" }},
                "auth": {{ "env": "OPENROUTER_API_KEY" }}
              }} }},
              "models": [{{
                "provider": "{provider}",
                "model": "{model}",
                "wire_protocol": "openai_responses",
                "cache_model": {{ "kind": "deterministic", "ttl_ms": 300000 }},
                "pricing": {{
                  "input_per_mtok_usd": 1.0,
                  "cached_input_per_mtok_usd": 0.1,
                  "cache_write_per_mtok_usd": 0.0,
                  "output_per_mtok_usd": 4.0
                }},
                "quality_prior": 0.7,
                "base_ttft_ms": 300.0,
                "ttft_ms_per_uncached_token": 0.001
              }}]
            }}"#
        )
    }

    let error = CatalogConfig::from_json(
        &one_model("openrouter", "~deepseek/deepseek-v4-flash-latest"),
        "test",
    )
    .expect_err(
        "a rolling-pointer model id mis-prices every turn after OpenRouter re-points it, \
         same as a duplicate identity or an off-scale prior",
    );
    assert!(
        matches!(
            &error,
            CatalogError::RollingModelAlias { model, .. }
                if model == "~deepseek/deepseek-v4-flash-latest"
        ),
        "{error}"
    );
    // The remedy in the message, not just the diagnosis: an operator reads
    // this in a boot log and needs the id to paste and then date.
    assert!(
        error
            .to_string()
            .contains("deepseek/deepseek-v4-flash-latest`"),
        "the refusal must end in the id with the marker gone: {error}"
    );

    // CONTROL 1: the same provider with the full dated id the example's own
    // `$comment` tells an operator to write. One character different, and it
    // loads — which is what makes the refusal about the alias marker rather
    // than about OpenRouter or about slashes in an id.
    CatalogConfig::from_json(
        &one_model("openrouter", "deepseek/deepseek-v4-flash-0731"),
        "test",
    )
    .expect("a frozen dated snapshot is exactly what this check is asking for");

    // CONTROL 2: the identical alias-shaped id under a provider that is not
    // OpenRouter. `~` means "whatever is newest" in one provider's id
    // vocabulary and is an ordinary character everywhere else, so refusing
    // it here would be this boundary inventing a rule for a file it cannot
    // read — see `ROLLING_ALIAS_PROVIDER`.
    CatalogConfig::from_json(
        &one_model("some-other-gateway", "~deepseek/deepseek-v4-flash-latest"),
        "test",
    )
    .expect("another provider's ids are opaque strings and not ours to shape-check");
}

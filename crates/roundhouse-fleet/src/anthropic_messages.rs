// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The second real provider client: Anthropic Messages, over two auth modes.
//!
//! Deliberately the same shape as [`crate::openai_responses`], line for line
//! where it can be: one `const SPOKEN` the client refuses to deviate from, a
//! static [`AnthropicMessagesClient::body`] separated from `execute` so the
//! request is assertable without a socket, one `route()` bundling the HTTP
//! client, the base URL, the headers and the whole credential, redaction
//! exhaustive by error variant, and
//! [`TurnCredential::Absent`] refused before a socket is opened. A second client
//! that invented its own arrangement of those parts would be a second place for
//! each of them to be got wrong, and the auth ruling's finding — that setting
//! the mode wrongly fails *silently* in both directions — applies here
//! unchanged.
//!
//! Five things genuinely differ from the Responses client, and each is a fact
//! about this API rather than a preference:
//!
//! 1. **A stored key's spelling is per-provider configuration, defaulting to
//!    `x-api-key`.** Anthropic's own convention is the bare `x-api-key` header,
//!    and sending `Authorization: Bearer sk-ant-…` to `api.anthropic.com` is a
//!    401 with a message that does not say why — but this dialect has a second
//!    GA provider, OpenRouter's `/messages` route, which authenticates the other
//!    way round. So the header is named by the provider definition and resolved
//!    at boot: [`StoredAuthStyle`].
//! 2. **`anthropic-version` is mandatory on every request** — see
//!    [`ANTHROPIC_VERSION`].
//! 3. **`max_tokens` is required by the schema**, so this client always sends
//!    one — see [`DEFAULT_MAX_TOKENS`].
//! 4. **The prompt goes out as several content blocks, not one string**, so a
//!    `cache_control` breakpoint has something to attach to. Anthropic caches
//!    *nothing* without an explicit breakpoint, so flat-string parity with the
//!    Responses client would zero the provider cache discount on every Anthropic
//!    turn — against the sentence this product is built to satisfy. Ruling R3.
//!    Up to two markers ride the blocks: the penultimate one, and — when the
//!    turn appended enough items to put the previous request's entry outside the
//!    provider's [`cache_markers::CACHE_LOOKBACK_BLOCKS`] window — one back
//!    where that entry lives. See [`cache_markers`] for the placement policy
//!    itself.
//! 5. **No route here follows a redirect, the stored one included.** The
//!    Responses client keeps an ordinary redirect-following transport for its
//!    own key; that is safe only because a stored OpenAI key rides
//!    `Authorization`, which `reqwest` strips when a 3xx crosses origins.
//!    Nothing strips `x-api-key`. See [`AnthropicMessagesClient::with_bases`].
//!
//! **What is never logged.** As in the Responses client: no line here renders a
//! credential, every upstream error body goes through [`TurnCredential::redact`]
//! first, and outbound credential headers are marked sensitive so `hyper` will
//! not print them in its own diagnostics.

mod cache_markers;
mod stream;
pub mod wire;

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::BoxStream;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde_json::{Value, json};

use roundhouse_core::control::TurnCredential;
use roundhouse_core::item::{Item, ItemContent, Role};
use roundhouse_core::routing::Target;

use crate::frontier::{
    FrontierClient, FrontierError, FrontierQuote, FrontierStream, MarkerPlacement, PreviousMarker,
};
use crate::usage::WireProtocol;
use stream::SseDecoder;
use wire::{CacheControl, ContentBlock, Extra, InputMessage, MessageRole};

/// Where a stored Anthropic key authenticates.
///
/// No `/v1` suffix, because [`DEFAULT_MESSAGES_PATH`] carries it — the example
/// catalog's `anthropic` stanza spells the same endpoint the other way round
/// (`base_url` with `/v1`, `routes.messages = "/messages"`) and both compose to
/// the same URL, which is the point of routes being data.
pub const DEFAULT_API_BASE: &str = "https://api.anthropic.com";

/// Where a forwarded Claude subscription seat authenticates.
///
/// The *same origin* as the stored-key base, which is the one structural
/// difference from the Responses client: a ChatGPT device login addresses
/// `chatgpt.com/backend-api/codex` rather than the platform API, whereas Claude
/// Code's OAuth bearer goes to `api.anthropic.com` exactly as an API key does
/// (read from Claude Code 2.1.42). The two bases stay separate
/// *fields* anyway, because a deployment that fronts a seat through a gateway
/// and its own key through another still needs to say so — and because a
/// forwarded credential must not be able to inherit a base URL that was
/// configured for our own.
pub const DEFAULT_PASS_THROUGH_BASE: &str = DEFAULT_API_BASE;

/// Where the Messages route lives under a base URL, absent a definition saying
/// otherwise.
///
/// Anthropic serves it here and so does OpenRouter's GA Messages route. A
/// deployment addressing something else states its own path in the catalog's
/// `providers` section.
pub const DEFAULT_MESSAGES_PATH: &str = "/v1/messages";

/// The API version every request must declare.
///
/// **Not a formality, and not a date to keep fresh.** Anthropic requires the
/// header on every request and rejects one without it; `2023-06-01` is the only
/// value the Messages API has ever had, and the vocabulary that has grown since
/// is gated by `anthropic-beta` instead. Pinned as a constant beside this
/// sentence so the next reader does not "update" it to a newer-looking date and
/// discover that every request 400s.
pub const ANTHROPIC_VERSION: &str = "2023-06-01";

/// The header [`ANTHROPIC_VERSION`] travels in.
const ANTHROPIC_VERSION_HEADER: HeaderName = HeaderName::from_static("anthropic-version");

/// The header a stored Anthropic key travels in.
///
/// Anthropic's convention, and the reason this client cannot simply reuse the
/// Responses client's bearer path. Nothing else in roundhouse reads or writes
/// this name today — the pass-through allowlist's Anthropic row is what makes it
/// readable at the edge, and it lands with this client.
const API_KEY_HEADER: HeaderName = HeaderName::from_static("x-api-key");

/// How a *stored* key is spelled on the way out.
///
/// **The dialect does not decide this; the provider does.** Anthropic's own
/// endpoint authenticates a key on [`API_KEY_HEADER`] and answers a bearer with
/// a 401 whose message does not say why. OpenRouter's GA `/messages` route
/// speaks the same dialect and authenticates only on `Authorization: Bearer` —
/// probed live, an `x-api-key` there answers `"Missing Authentication header"`.
/// So a client that hardcoded either spelling makes the other provider
/// unreachable, which matters because OpenRouter's route is the second
/// `anthropic_messages`-speaking provider.
///
/// **Configuration resolved at boot, never a host sniff at dispatch.** The
/// alternative — matching on the base URL, or on the provider name, inside
/// `route()` — would put a routing decision in a `contains("anthropic.com")`,
/// silently mis-authenticate every gateway and proxy that fronts either
/// provider under a third hostname, and give an operator no line to edit when
/// it got it wrong. A provider definition already says where its traffic goes
/// and where its key lives; which header the key rides in is the same kind of
/// fact and belongs beside them, so the boundary can refuse a spelling nobody
/// implements instead of a turn failing 401 one tenant at a time.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum StoredAuthStyle {
    /// `x-api-key: <key>`, bare. Anthropic's first-party convention and the
    /// default a definition gets by saying nothing.
    #[default]
    XApiKey,
    /// `Authorization: Bearer <key>`. OpenRouter's `/messages` route.
    Bearer,
}

impl StoredAuthStyle {
    /// Every spelling a definition may name, in the order a refusal lists them.
    pub const ALL: [StoredAuthStyle; 2] = [StoredAuthStyle::XApiKey, StoredAuthStyle::Bearer];

    /// How a configuration file spells this style.
    ///
    /// Same argument [`WireProtocol::wire_name`] makes for itself: a refusal
    /// should name the value the way the operator would write it, and `{:?}`
    /// would say `XApiKey`, which appears in no file anyone can go and edit.
    pub fn wire_name(&self) -> &'static str {
        match self {
            StoredAuthStyle::XApiKey => "x_api_key",
            StoredAuthStyle::Bearer => "bearer",
        }
    }

    /// The style a file named, or `None` for a spelling nothing implements.
    ///
    /// `None` rather than a default, so the config boundary refuses a typo at
    /// load. Silently falling back to `x_api_key` would send a deployment's
    /// OpenRouter key out in a header that provider ignores, and the symptom —
    /// a 401 on every turn — names neither the file nor the field.
    pub fn from_wire_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|style| style.wire_name() == name)
    }
}

/// What this client asks for when the quote does not say.
///
/// **Anthropic requires `max_tokens` on every request** — it is one of the three
/// required properties of `CreateMessageParams` — so unlike the Responses
/// client's optional `max_output_tokens`, there is no "let the model decide"
/// here. The trade a number has to make: too low truncates an agentic turn
/// mid-answer, which arrives at the client as `stop_reason: max_tokens` and
/// costs a whole turn's input to retry; too high asks for a ceiling some models
/// reject outright as above their maximum. 8192 is the largest value every
/// current Claude model accepts without an output-extension beta, which makes it
/// the largest safe answer rather than the most generous one.
///
/// **Reached only when the caller declared no ceiling** — see
/// [`FrontierQuote::output_token_cap`]. Until M11.1's F1 this fell back to
/// `expected_output_tokens` instead, which made the router's *pricing estimate*
/// (256 by default) the upstream ceiling and truncated every real answer at
/// roughly a paragraph.
pub const DEFAULT_MAX_TOKENS: u32 = 8192;

/// The cache lifetime a `1h` marker asks for, in milliseconds. The only other
/// lifetime the API offers is the default, which is the field omitted.
const ONE_HOUR_MS: u64 = 3_600_000;

/// Anthropic's own default lifetime, in milliseconds — what a marker with no
/// `ttl` field at all means.
///
/// `pub(crate)` rather than private: `frontier::requested_cache_lifetime`
/// needs the same number to decide whether an `InactivityDecay` ceiling
/// still fits inside the wire's silent default.
pub(crate) const DEFAULT_CACHE_TTL_MS: u64 = 300_000;

/// The cache lifetimes Anthropic's Messages wire actually offers.
///
/// **Typed rather than a raw millisecond count**, so a catalog entry that
/// declares a TTL neither spelling means is refused at the boundary instead
/// of silently downgraded to the default the provider assumes when `ttl` is
/// missing — see [`Self::from_ttl_ms`] and the catalog's
/// `UnsupportedCacheLifetime` refusal. Every reader of
/// [`FrontierQuote::cache_lifetime`](crate::frontier::FrontierQuote::cache_lifetime)
/// matches both variants exhaustively, so a third lifetime this wire ever
/// grew would fail to compile here rather than fall through a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheLifetime {
    /// No `ttl` field at all — Anthropic's own five-minute default.
    Default,
    /// An explicit `1h` marker.
    OneHour,
}

impl CacheLifetime {
    /// The wire's own spelling, or `None` for the field omitted.
    pub fn wire(self) -> Option<&'static str> {
        match self {
            CacheLifetime::Default => None,
            CacheLifetime::OneHour => Some(wire::CACHE_TTL_1H),
        }
    }

    /// Resolve a catalog's millisecond TTL into the wire's own vocabulary.
    ///
    /// `None` for any value neither spelling means — the catalog boundary
    /// refuses that at load (`catalog_config.rs`'s `UnsupportedCacheLifetime`),
    /// so a target that reaches a dispatch has already had this succeed once.
    pub fn from_ttl_ms(ttl_ms: u64) -> Option<Self> {
        match ttl_ms {
            DEFAULT_CACHE_TTL_MS => Some(CacheLifetime::Default),
            ONE_HOUR_MS => Some(CacheLifetime::OneHour),
            _ => None,
        }
    }

    /// A fresh `cache_control` breakpoint at this lifetime.
    ///
    /// The one place a fresh marker is built from a lifetime, so
    /// [`AnthropicMessagesClient::body`] holds a typed `CacheLifetime` end to
    /// end rather than lowering it to the wire's `Option` and re-matching
    /// that. [`cache_markers::normalize_marker_lifetimes`] also decodes
    /// `wire()` into a marker, but it rewrites a forwarded marker's `ttl`
    /// field in place rather than constructing one.
    pub(super) fn control(self) -> CacheControl {
        match self.wire() {
            Some(ttl) => CacheControl::ephemeral_for(ttl),
            None => CacheControl::ephemeral(),
        }
    }
}

/// The dialect this client serializes. Anything else is refused rather than
/// mis-serialized — see [`FrontierError::UnsupportedDialect`].
const SPOKEN: WireProtocol = WireProtocol::AnthropicMessages;

/// Where this client's conversation markers go, given a request's segment
/// count, its toolbox as this dialect restates it, and the ledger's record of
/// the previous request's placement.
///
/// **The one path from a quote to [`cache_markers::plan`]**, taken by the body
/// this client sends and by [`marker_placement`], which the engine records.
/// Two paths would be two ways to count the riding markers, and a recorded
/// placement that differs from the sent one is the fleet-redis-3 defect again
/// one level up. Marker lifetimes may be normalized before this is asked; that
/// rewrites a marker's lifetime, never whether it is there.
fn marker_plan(
    segment_count: usize,
    tools: Option<&Value>,
    previous: PreviousMarker,
) -> cache_markers::MarkerPlan {
    cache_markers::plan(
        segment_count,
        cache_markers::breakpoints_in(tools),
        previous,
    )
}

/// Where `quote`'s request puts its last conversation marker, for the ledger.
///
/// Fallible exactly where [`AnthropicMessagesClient::body`] is before it
/// places a marker: a segment structure that does not describe its prompt, or
/// a toolbox this dialect cannot restate, is a request that is never sent and
/// therefore has no placement.
pub(crate) fn marker_placement(quote: &FrontierQuote) -> Result<MarkerPlacement, FrontierError> {
    let segments = quote.segments()?;
    let (tools, _) = quote.tools_for(SPOKEN)?;
    Ok(
        match marker_plan(segments.len(), tools.as_ref(), quote.previous_marker).last() {
            Some(index) => MarkerPlacement::Block(index),
            None => MarkerPlacement::Unplaced,
        },
    )
}

/// The message role an item of `role` is sent under.
///
/// Spelled out with no wildcard, so a sixth item role fails to compile here
/// rather than landing on whichever side a wildcard picked. System and
/// developer items stay in place as user-side blocks rather than moving to the
/// top-level `system` field: a system item in mid-log must not jump ahead of
/// earlier user items. The per-role layout moves message boundaries and
/// nothing else; the tool-blocks layout also changes the form of tool calls
/// and tool results, and of nothing else.
fn wire_role(role: Role) -> MessageRole {
    match role {
        Role::Assistant => MessageRole::Assistant,
        Role::System | Role::Developer | Role::User | Role::Tool => MessageRole::User,
    }
}

/// Whether a conversation of these wire roles may go out as several messages.
///
/// Only when the first and last messages are both user-side. The API wants a
/// user message first, and a trailing assistant message is a prefill some
/// models refuse; either way the one-message body is the safe answer.
fn user_ends(wire: &[MessageRole]) -> bool {
    wire.first() == Some(&MessageRole::User) && wire.last() == wire.first()
}

/// One message per run of blocks with the same wire role.
fn group(blocks: impl IntoIterator<Item = (MessageRole, ContentBlock)>) -> Vec<InputMessage> {
    let mut messages: Vec<InputMessage> = Vec::new();
    for (role, block) in blocks {
        match messages.last_mut() {
            Some(message) if message.role == role => message.content.push(block),
            _ => messages.push(InputMessage::new(role, vec![block])),
        }
    }
    messages
}

/// `blocks` grouped into messages: one user message holding them all, or, when
/// `roles` names one role per block, a new message wherever the wire role
/// changes.
///
/// Only the message boundaries move. The blocks, their order and their markers
/// are the caller's, so a marker placed over the flat sequence lands on the
/// same block either way. The per-role layout applies only between two
/// user-side ends; see [`user_ends`].
fn lay_out(blocks: Vec<ContentBlock>, roles: &[Role]) -> Vec<InputMessage> {
    let wire: Vec<MessageRole> = roles.iter().copied().map(wire_role).collect();
    if !user_ends(&wire) {
        return vec![InputMessage::new(MessageRole::User, blocks)];
    }
    group(wire.into_iter().zip(blocks))
}

/// Whether `id` can name a `tool_use` or `tool_result` block.
///
/// Anthropic's endpoint is reported to answer an id outside `[A-Za-z0-9_-]`
/// with a 400. The pattern is quoted in error messages other clients have
/// published; it is not in the pinned spec.
fn is_tool_id(id: &str) -> bool {
    !id.is_empty()
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}

/// The per-role messages with each tool call a `tool_use` block and each tool
/// result a `tool_result` block, or `None` when the conversation cannot be
/// said that way.
///
/// `segments` and `items` are the ones [`FrontierQuote::segments`] proved to
/// agree, so every other item goes out as its canonical slice and a marker
/// planned for index `i` rides block `i` whatever its type. `None` means the
/// caller sends the text body, whole: a call sent as a block with its result
/// as text, or the reverse, is a pairing the API rejects.
fn lay_out_tool_blocks(
    segments: &[&str],
    items: &[Item],
    marker: impl Fn(usize) -> Option<CacheControl>,
) -> Option<Vec<InputMessage>> {
    let wire: Vec<MessageRole> = items.iter().map(|item| wire_role(item.role)).collect();
    if !user_ends(&wire) {
        return None;
    }
    let mut blocks = Vec::with_capacity(segments.len() + 1);
    for (index, ((segment, item), role)) in segments.iter().zip(items).zip(wire).enumerate() {
        match &item.content {
            ItemContent::ToolCall {
                call_id,
                name,
                arguments,
                namespace: _,
            } => {
                // The wire wants an object; anything else cannot be a block.
                let input = serde_json::from_str::<Value>(arguments)
                    .ok()
                    .filter(Value::is_object)?;
                if !is_tool_id(call_id) {
                    return None;
                }
                blocks.push((
                    role,
                    ContentBlock::ToolUse {
                        id: call_id.clone(),
                        name: name.clone(),
                        input,
                        cache_control: marker(index),
                        extra: Extra::new(),
                    },
                ));
            }
            ItemContent::ToolResult { call_id, output } => {
                if !is_tool_id(call_id) {
                    return None;
                }
                blocks.push((
                    role,
                    ContentBlock::ToolResult {
                        tool_use_id: call_id.clone(),
                        content: Value::String(output.clone()),
                        is_error: false,
                        cache_control: marker(index),
                        extra: Extra::new(),
                    },
                ));
                // Only the last segment can be longer than its render: the
                // handoff note the engine appends. It must not be lost.
                if index + 1 == segments.len() {
                    let note = &segment[item.render().len()..];
                    if !note.is_empty() {
                        blocks.push((role, ContentBlock::text(note)));
                    }
                }
            }
            ItemContent::Text { .. }
            | ItemContent::Thinking { .. }
            | ItemContent::RedactedThinking { .. }
            | ItemContent::Opaque { .. } => blocks.push((
                role,
                ContentBlock::Text {
                    text: (*segment).to_string(),
                    cache_control: marker(index),
                    extra: Extra::new(),
                },
            )),
        }
    }
    let messages = group(blocks);
    tool_blocks_pair(&messages).then_some(messages)
}

/// Whether every `tool_result` answers the assistant message right before
/// it, the way the API checks.
///
/// A `tool_use` only in an assistant message and a `tool_result` only in a
/// user one; a user message's results lead it, and their ids are exactly the
/// `tool_use` ids of the assistant message before it, each once. The first
/// message has nothing to answer.
fn tool_blocks_pair(messages: &[InputMessage]) -> bool {
    let mut asked: Vec<&str> = Vec::new();
    for message in messages {
        let mut uses = Vec::new();
        let mut results = Vec::new();
        for block in &message.content {
            match block {
                ContentBlock::ToolUse { id, .. } => uses.push(id.as_str()),
                ContentBlock::ToolResult { tool_use_id, .. } => results.push(tool_use_id.as_str()),
                _ => {}
            }
        }
        match message.role {
            MessageRole::Assistant => {
                if !results.is_empty() {
                    return false;
                }
                asked = uses;
            }
            MessageRole::User => {
                let leading = message
                    .content
                    .iter()
                    .take_while(|block| matches!(block, ContentBlock::ToolResult { .. }))
                    .count();
                if !uses.is_empty() || leading != results.len() {
                    return false;
                }
                let mut expected = std::mem::take(&mut asked);
                expected.sort_unstable();
                results.sort_unstable();
                if results != expected || results.windows(2).any(|pair| pair[0] == pair[1]) {
                    return false;
                }
            }
        }
    }
    true
}

/// Executes turns against an Anthropic-Messages upstream.
///
/// Two `reqwest::Client`s so that a forwarded seat token never shares a
/// connection pool with the deployment's own key — pools are per client. What
/// is *not* a difference between them is the redirect policy: **both refuse
/// redirects**, which is the one place this client departs from the Responses
/// client's arrangement rather than mirroring it.
pub struct AnthropicMessagesClient {
    /// For stored keys. Redirects disabled — see [`Self::with_bases`].
    direct: reqwest::Client,
    /// For forwarded credentials. Redirects disabled, so a credential cannot
    /// follow one to another origin.
    forwarding: reqwest::Client,
    api_base: String,
    pass_through_base: String,
    /// The path under the base URL that a Messages request is POSTed to.
    messages_path: String,
    /// Static headers this provider asked for, sent on every request.
    ///
    /// Applied *before* the credential headers and never after — see
    /// [`Self::route`]. A definition that could overwrite `x-api-key` would be a
    /// file that is not the credential file deciding whose money a turn spends.
    extra_headers: HeaderMap,
    /// Which header a stored key goes out in for this provider, decided at
    /// boot. See [`StoredAuthStyle`].
    stored_auth_style: StoredAuthStyle,
}

impl AnthropicMessagesClient {
    /// A client against the published endpoints.
    pub fn new() -> Result<Self, FrontierError> {
        Self::with_bases(DEFAULT_API_BASE, DEFAULT_PASS_THROUGH_BASE)
    }

    /// The same client against named base URLs.
    ///
    /// **Every credential-bearing route is built redirect-disabled here, and the
    /// Responses client's split does not transfer.** That client keeps an
    /// ordinary redirect-following transport for its stored key, on the argument
    /// that roundhouse's own key following a 3xx is a smaller problem than a
    /// user's session token doing so. The argument depends on a fact about the
    /// *header*: a stored OpenAI key rides `Authorization`, which is one of the
    /// five names `reqwest`'s cross-host redirect sanitizer strips — so on that
    /// wire "follows a redirect" and "presents the key at the new origin" are
    /// different things. On this wire they are the same thing. A stored
    /// Anthropic key rides `x-api-key` and the allowlist row lets a forwarded
    /// one ride it too; `reqwest` strips `Authorization`, `Cookie`, `Cookie2`,
    /// `Proxy-Authorization` and `WWW-Authenticate`, and nothing else — so a
    /// followed redirect hands the deployment's long-lived key to whatever
    /// origin the `Location` names, bare, with nothing said. `anthropic-version`
    /// would ride along too; it is not a secret, which is why the rule is stated
    /// over credential-bearing *routes* rather than over one header name.
    pub fn with_bases(
        api_base: impl Into<String>,
        pass_through_base: impl Into<String>,
    ) -> Result<Self, FrontierError> {
        let build = || {
            reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .map_err(|source| {
                    FrontierError::Upstream(format!("could not build an HTTP client: {source}"))
                })
        };
        Ok(Self {
            direct: build()?,
            forwarding: build()?,
            api_base: trim_base(api_base.into()),
            pass_through_base: trim_base(pass_through_base.into()),
            messages_path: DEFAULT_MESSAGES_PATH.to_string(),
            extra_headers: HeaderMap::new(),
            stored_auth_style: StoredAuthStyle::default(),
        })
    }

    /// Serve the Messages route at a path other than [`DEFAULT_MESSAGES_PATH`].
    pub fn with_messages_path(mut self, path: impl Into<String>) -> Self {
        self.messages_path = path.into();
        self
    }

    /// Spell a stored key for this provider the way it authenticates.
    ///
    /// A builder rather than an argument to `route()`, because the answer is a
    /// property of the provider this client was composed for and not of the turn
    /// being dispatched — see [`StoredAuthStyle`] for why that distinction is
    /// the whole fix. Absent a call, the first-party convention stands.
    pub fn with_stored_auth_style(mut self, style: StoredAuthStyle) -> Self {
        self.stored_auth_style = style;
        self
    }

    /// Send `headers` on every request this client makes.
    ///
    /// Fallible for the reason [`Self::new`] is: a header name or value the HTTP
    /// stack will not accept is a configuration mistake, and discovering it at
    /// the first dispatch would fail one tenant's turn for a line in a file. The
    /// composition root turns this into a boot refusal.
    ///
    /// Values are **not** marked sensitive: these are identification headers a
    /// gateway asks for, written in a file that is not the credential file. A key
    /// does not belong here — it travels on the quote.
    pub fn with_extra_headers<I>(mut self, headers: I) -> Result<Self, FrontierError>
    where
        I: IntoIterator<Item = (String, String)>,
    {
        for (name, value) in headers {
            let parsed = HeaderName::from_bytes(name.as_bytes())
                .ok()
                .zip(HeaderValue::from_str(&value).ok())
                .ok_or_else(|| {
                    FrontierError::Upstream(format!(
                        "`{name}` is not a header this client can send; refusing to build a \
                         transport that would drop a header a provider asked for"
                    ))
                })?;
            self.extra_headers.insert(parsed.0, parsed.1);
        }
        Ok(self)
    }

    /// The request body this quote becomes.
    ///
    /// Separated from [`Self::execute`] so it can be asserted without a socket,
    /// and fallible where the Responses client's is not: this one *slices* the
    /// prompt, and a segment structure that does not describe the string it
    /// belongs to would silently change what the model is asked.
    ///
    /// [`WireProtocol::enforce_usage_reporting`] runs on every body this client
    /// builds. It adds nothing on this dialect — Messages reports usage
    /// unconditionally, if in two halves — and it is wired anyway, because the
    /// obligation belongs to the client rather than to the dialect that
    /// currently happens to need no help.
    fn body(quote: &FrontierQuote, model: &str) -> Result<Value, FrontierError> {
        let segments = quote.segments()?;
        // **Resolved before anything is built, because it can refuse.** A
        // toolbox this client cannot restate in its own dialect is a turn that
        // must not reach a socket — see [`FrontierQuote::tools_for`] — and
        // resolving it first is what keeps the refusal ahead of the work rather
        // than beside it.
        let (tools, tool_choice) = quote.tools_for(SPOKEN)?;
        // Tools and conversation markers share the target's cache lifetime.
        let lifetime = quote.cache_lifetime;
        // Tools precede messages, so shorter tool markers would violate the
        // provider's TTL order. Matching the target also keeps its quoted
        // lifetime consistent with the request.
        let tools = tools.map(|mut tools| {
            cache_markers::normalize_marker_lifetimes(&mut tools, lifetime);
            tools
        });
        // **How many `cache_control` breakpoints are already riding this
        // request before roundhouse adds its own.**
        //
        // Anthropic caps a request at four cache breakpoints and answers a
        // fifth with a 400 — and the tools are the one part of this body
        // roundhouse forwards rather than originates, so the client's own
        // breakpoint positions remain unchanged. Claude Code sets one on its last
        // tool; a client that sets four has spent the whole allowance, and the
        // block breakpoint below would be the fifth. Counting rather than
        // assuming, because "the client sends at most one" is a fact about one
        // client at one version, and being wrong about it 400s every turn.
        //
        // The client's *item-level* breakpoints do not appear here: the serve
        // surface strips those, since roundhouse rebuilds every prompt from its
        // own log and a breakpoint from a different rendering names nothing in
        // this one.
        //
        // Where this request's own markers go — the whole placement policy,
        // and why it is what it is, lives in `cache_markers`: `plan()` takes
        // the scalars the essay there is about, and its own table test pins
        // the arithmetic. What stays here are the tests that are actually
        // about the serialized body rather than the arithmetic: TTL
        // normalization, the tool-marker allowance interaction, and the
        // end-to-end lookback guard. Reached through `marker_plan`, the one
        // path `marker_placement` also takes, so the placement the ledger
        // records is the placement this body carries.
        let plan = marker_plan(segments.len(), tools.as_ref(), quote.previous_marker);
        // Built out of [`wire::ContentBlock`] rather than hand-written JSON,
        // because this is the one place roundhouse *originates* this wire's
        // vocabulary and R1's rule is "typed where roundhouse reads or
        // originates". A `json!` literal here would be a second spelling of
        // `"type": "text"` that the module's pinning tests do not cover, and it
        // would keep spelling it after an upstream rename that turned those
        // tests red.
        // Both block markers take the lifetime decided above, from the target's
        // own catalog entry. They cache two stretches of one prefix for one
        // target, so a longer lifetime on one of them would leave the router
        // pricing warmth the other marker had already let expire.
        let control = || lifetime.control();
        let marker = |index: usize| plan.contains(index).then(control);
        let text_blocks = || -> Vec<ContentBlock> {
            segments
                .iter()
                .enumerate()
                .map(|(index, text)| ContentBlock::Text {
                    text: (*text).to_string(),
                    cache_control: marker(index),
                    extra: Extra::new(),
                })
                .collect()
        };
        let messages = if quote.segment_items.is_empty() {
            lay_out(text_blocks(), &quote.segment_roles)
        } else {
            // Items carry the roles here; `segments()` refuses a quote with
            // both. A conversation that cannot be said in tool blocks is
            // sent as the per-role text.
            let roles: Vec<Role> = quote.segment_items.iter().map(|item| item.role).collect();
            lay_out_tool_blocks(&segments, &quote.segment_items, &marker)
                .unwrap_or_else(|| lay_out(text_blocks(), &roles))
        };
        // `expect` and not a `?`: these are owned `String`s, JSON values and a
        // fixed struct, so the only way this fails is a serde bug. Routing it
        // through `FrontierError::Upstream` would be worse than a panic,
        // because that arm is the one the redaction path scrubs an
        // *upstream's* words out of — putting our own sentences in it makes
        // the arm mean two things.
        let messages = serde_json::to_value(messages).expect("blocks serialize");

        let mut body = json!({
            "model": model,
            // Required by the schema; see `DEFAULT_MAX_TOKENS`. The client's
            // declared ceiling and never the router's estimate — the two were
            // one field until M11.1's F1, and reading the estimate here capped
            // every answer at the 256 tokens the *pricing* default happened to
            // be.
            "max_tokens": quote.output_token_cap.unwrap_or_else(Self::default_max_tokens),
            "stream": true,
            // **One user message, several blocks, by default.** Structural
            // parity with the Responses client, which also wraps the whole
            // render in one user message: the prompt is a single
            // `<|role|>`-prefixed projection of the log, and re-deriving roles
            // from it here would be a second projection able to disagree with
            // `rendered()` — and therefore with `turn_id_for` and every block
            // hash. The blocks are a *slicing* of that one string, which is
            // why the segments are asserted to rejoin to it byte-exactly. A
            // target whose quote carries roles gets the same blocks split at
            // role changes instead; see `lay_out`. One whose quote carries
            // items also sends tool calls and results as tool blocks, built
            // from items `segments()` proved render to their slices; see
            // `lay_out_tool_blocks`.
            "messages": messages,
        });
        // **The client's tool definitions, verbatim but for the marker
        // lifetimes normalized above.**
        //
        // This is the one part of a Messages request roundhouse forwards rather
        // than originates, and the asymmetry with the blocks above is the whole
        // point of [`FrontierQuote::tools`] being JSON. The blocks are a slicing
        // of roundhouse's own render, so they are typed and built here. The
        // tools are the *client's* declaration of what its own process can run —
        // twenty-four of them on a real Claude Code turn, several carrying
        // input schemas this build has never modelled and one carrying the
        // client's own `cache_control` breakpoint — and there is nothing for
        // roundhouse to be right about in them. Re-encoding through a type would
        // drop what it did not know, and the model would then be told about a
        // smaller toolbox than the client has: a client whose tools silently
        // stop working, never an error.
        //
        // Absent means absent: no key at all rather than `null`, because
        // `"tools": null` and `"tool_choice": null` are properties the schema
        // does not accept, and sending them would 400 every turn from an
        // internal caller that has no tools — the judge, the validate loop, an
        // MCP turn.
        //
        // **"Verbatim" is now a property of the *pairing*, not of this line.**
        // `tools_for` above hands back the client's own bytes whenever the
        // declaring surface spoke this dialect — the ordinary path, and the one
        // the paragraph above describes — and a faithful restatement of the
        // plain function-tool core when it did not, having already refused
        // anything it could not restate (M11.2a, F1).
        if let Some(tools) = tools {
            body["tools"] = tools;
        }
        if let Some(tool_choice) = tool_choice {
            body["tool_choice"] = tool_choice;
        }
        if Self::thinking_disabled_for(model) {
            body["thinking"] = json!({ "type": "disabled" });
        }
        quote.wire_protocol.enforce_usage_reporting(&mut body);
        Ok(body)
    }

    fn default_max_tokens() -> u32 {
        std::env::var("ROUNDHOUSE_DEFAULT_MAX_TOKENS")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_MAX_TOKENS)
    }

    fn thinking_disabled_in(model: &str, list: &str) -> bool {
        list.split(',').any(|entry| {
            let trimmed = entry.trim();
            !trimmed.is_empty() && trimmed == model
        })
    }

    fn thinking_disabled_for(model: &str) -> bool {
        std::env::var("ROUNDHOUSE_DISABLE_THINKING_MODELS")
            .map(|list| Self::thinking_disabled_in(model, &list))
            .unwrap_or(false)
    }

    /// The headers, the base URL and the HTTP client this credential implies.
    ///
    /// One function, because the three answers must not be reachable
    /// separately: a caller that picked the pass-through base and the
    /// stored-key transport would send a user's seat token down a connection
    /// pool the deployment's own key shares, and nothing would say so. Since F1
    /// the redirect policy is no longer one of the differences — both
    /// transports refuse redirects — which makes the pool the whole of what
    /// picking the wrong one costs, and it is still not a choice a caller
    /// should be able to make one half of.
    fn route<'a>(
        &'a self,
        credential: &'a TurnCredential,
        provider: &str,
    ) -> Result<Route<'a>, FrontierError> {
        match credential {
            TurnCredential::Stored(_) => {
                // Through `require_api_key` rather than by matching the secret
                // out: that is the one seam that yields plaintext.
                let key = credential.require_api_key(provider)?;
                let mut headers = self.extra_headers.clone();
                // **The spelling was decided at boot, not here**, and the
                // `match` is what keeps that true: there is no `provider`
                // string, no base URL and no hostname in this arm, so a third
                // provider gets a line in a catalog file rather than a branch
                // in a dispatch path. `x-api-key` carries the key bare and the
                // bearer carries it prefixed — the one detail a reader porting
                // either client would get wrong in the other direction.
                let (header, value) = match self.stored_auth_style {
                    StoredAuthStyle::XApiKey => (API_KEY_HEADER, key.to_string()),
                    StoredAuthStyle::Bearer => {
                        (reqwest::header::AUTHORIZATION, format!("Bearer {key}"))
                    }
                };
                // Seeded with the provider's static headers, then the credential
                // on top: a definition cannot displace the one header that
                // decides whose money this turn spends.
                headers.insert(
                    header,
                    sensitive(&value).ok_or_else(|| {
                        FrontierError::Upstream(
                            "the resolved key cannot be put in a header value".to_string(),
                        )
                    })?,
                );
                Ok(Route {
                    client: &self.direct,
                    base: &self.api_base,
                    headers: self.envelope(headers),
                    credential,
                })
            }
            TurnCredential::Forwarded(forwarded) => {
                let mut headers = self.extra_headers.clone();
                for (name, value) in forwarded.headers() {
                    // Both halves are already bounded: the name comes from the
                    // allowlist and the value passed the edge's forwardable
                    // check. A failure here is therefore a bug rather than
                    // hostile input, and dropping the header silently would turn
                    // it into an anonymous upstream request -- so it is refused
                    // instead. On this provider that matters more than on the
                    // other one: stripping `anthropic-beta` from a subscription
                    // seat is a documented 401.
                    let (name, value) = HeaderName::from_bytes(name.as_bytes())
                        .ok()
                        .zip(sensitive(value))
                        .ok_or_else(|| {
                            FrontierError::Upstream(format!(
                                "the forwarded header `{name}` is not a header this client can \
                                 send; refusing to send the request without it"
                            ))
                        })?;
                    headers.insert(name, value);
                }
                Ok(Route {
                    client: &self.forwarding,
                    base: &self.pass_through_base,
                    headers: self.envelope(headers),
                    credential,
                })
            }
            // The loud refusal, spelled once in `require_api_key` so this client
            // and every other one say the same thing.
            TurnCredential::Absent => Err(credential
                .require_api_key(provider)
                .expect_err("Absent never yields a key")
                .into()),
        }
    }

    /// Stamp the API version onto a route's headers.
    ///
    /// **Last, on both routes, and it wins over everything.** The version header
    /// describes the body *this client* serialized, not the body some other
    /// client sent: a request built here is a fresh Messages body from
    /// roundhouse's own log, so a value copied from a catalog file or forwarded
    /// from a caller would be describing a request that no longer exists. The
    /// caller's own `anthropic-beta` still rides verbatim — that one names
    /// features, and stripping it from a seat is a 401.
    fn envelope(&self, mut headers: HeaderMap) -> HeaderMap {
        headers.insert(
            ANTHROPIC_VERSION_HEADER,
            HeaderValue::from_static(ANTHROPIC_VERSION),
        );
        headers
    }
}

/// Everything one auth mode decides, resolved together.
struct Route<'a> {
    client: &'a reqwest::Client,
    base: &'a str,
    headers: HeaderMap,
    /// The whole credential, held past the request for one job: redacting it
    /// back out of whatever the upstream says. The whole credential and not the
    /// forwarded half, so the redaction path cannot be reached with a credential
    /// it does not scrub — see the Responses client's field of the same name.
    credential: &'a TurnCredential,
}

#[async_trait]
impl FrontierClient for AnthropicMessagesClient {
    async fn execute(&self, quote: &FrontierQuote) -> Result<FrontierStream, FrontierError> {
        let Target::Frontier { provider, model } = &quote.target else {
            return Err(FrontierError::UnknownProvider(format!(
                "{:?} is not a frontier target",
                quote.target
            )));
        };
        if quote.wire_protocol != SPOKEN {
            return Err(FrontierError::UnsupportedDialect {
                expected: SPOKEN.wire_name(),
                got: quote.wire_protocol.wire_name(),
                target: format!("{provider}/{model}"),
            });
        }

        let body = Self::body(quote, model)?;
        let route = self.route(&quote.credential, provider)?;
        let response = route
            .client
            .post(format!("{}{}", route.base, self.messages_path))
            .headers(route.headers.clone())
            .json(&body)
            .send()
            .await
            .map_err(|source| {
                // A transport error's `Display` includes the URL but never a
                // header, so there is nothing to redact here -- stated because
                // the next person to add context to this message needs to know
                // it is not exempt.
                //
                // `is_timeout` is read here and nowhere else: it is a fact the
                // transport knows and nothing downstream can recover, and it is
                // the difference between an attempt row that says the provider
                // was unreachable and one that says it was slow.
                FrontierError::Transport {
                    timed_out: source.is_timeout(),
                    message: source.to_string(),
                }
            })?;

        let status = response.status();
        // **A redirect is refused by name rather than reported as a bare 3xx.**
        // Both transports are redirect-disabled, so this arm is what the policy
        // actually *does* — and a 3xx body is empty, which would otherwise leave
        // an operator with "the upstream answered 307:" and nothing to act on.
        // The `Location` is the diagnosis (a gateway pointing somewhere nobody
        // configured), so it is named, through the same redaction every other
        // upstream-supplied string in this module goes through.
        if status.is_redirection() {
            let location = response
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|value| value.to_str().ok())
                .map(|value| route.credential.redact(value.to_string()))
                .unwrap_or_else(|| "an unnamed location".to_string());
            return Err(FrontierError::Status {
                status: status.as_u16(),
                message: format!(
                    "the upstream redirected to `{location}`, which this client refuses to \
                     follow: every route here carries a credential in a header `reqwest` \
                     does not strip on a cross-host redirect, so following one would \
                     present it at an origin nobody configured"
                ),
            });
        }
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(FrontierError::Status {
                status: status.as_u16(),
                message: route.credential.redact(body),
            });
        }

        Ok(decode(
            Box::pin(response.bytes_stream()),
            route.credential.clone(),
        ))
    }
}

/// A byte stream from the upstream, as [`FrontierChunk`](crate::FrontierChunk)s.
///
/// Takes an owned [`TurnCredential`] rather than a borrow because the stream
/// outlives this call: it is handed to the engine, which reads it against a
/// deadline. That is the same clone the redaction needs anyway.
fn decode(
    mut bytes: BoxStream<'static, reqwest::Result<bytes::Bytes>>,
    credential: TurnCredential,
) -> FrontierStream {
    let state = (SseDecoder::default(), false);
    futures::stream::unfold(
        (bytes_state(&mut bytes), state, credential),
        |(mut bytes, (mut decoder, mut stopped), credential)| async move {
            loop {
                if let Some(chunk) = decoder.next_chunk() {
                    return Some((Ok(chunk), (bytes, (decoder, stopped), credential)));
                }
                if stopped || decoder.finished() {
                    return None;
                }
                let fed = match bytes.next().await {
                    Some(Ok(piece)) => decoder.feed(&piece),
                    Some(Err(source)) => Err(FrontierError::Upstream(format!(
                        "the upstream stream ended early: {source}"
                    ))),
                    None => decoder.eof().map(|()| stopped = true),
                };
                if let Err(error) = fed {
                    // Stop after the error: a decoder that has refused its input
                    // has no business being fed more of it.
                    return Some((
                        Err(redact_error(&credential, error)),
                        (bytes, (decoder, true), credential),
                    ));
                }
            }
        },
    )
    .boxed()
}

/// Move the boxed byte stream into the fold's state.
fn bytes_state(
    bytes: &mut BoxStream<'static, reqwest::Result<bytes::Bytes>>,
) -> BoxStream<'static, reqwest::Result<bytes::Bytes>> {
    std::mem::replace(bytes, futures::stream::empty().boxed())
}

/// The same error with any echoed credential removed.
///
/// Every error leaving this module goes through here or through
/// [`TurnCredential::redact`] directly. Two arms can carry an upstream's words —
/// [`FrontierError::Upstream`] and [`FrontierError::Status`] — and both are
/// scrubbed; the others are this client's own sentences. The match is exhaustive
/// rather than a wildcard so that a variant added later cannot join the list of
/// things that carry a body without somebody deciding it should.
fn redact_error(credential: &TurnCredential, error: FrontierError) -> FrontierError {
    match error {
        FrontierError::Upstream(message) => FrontierError::Upstream(credential.redact(message)),
        FrontierError::Status { status, message } => FrontierError::Status {
            status,
            message: credential.redact(message),
        },
        other @ (FrontierError::UnknownProvider(_)
        | FrontierError::Credential(_)
        | FrontierError::MalformedQuote(_)
        | FrontierError::UntranslatableTools { .. }
        | FrontierError::UnsupportedDialect { .. }
        | FrontierError::UnsupportedCacheLifetime { .. }
        | FrontierError::Transport { .. }) => other,
    }
}

/// A header value the HTTP stack will not print in its own diagnostics.
fn sensitive(value: &str) -> Option<HeaderValue> {
    let mut value = HeaderValue::from_str(value).ok()?;
    value.set_sensitive(true);
    Some(value)
}

/// A base URL with any trailing slash removed, so `{base}/v1/messages` is one
/// slash rather than two — some gateways route on the exact path.
fn trim_base(base: String) -> String {
    base.trim_end_matches('/').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use roundhouse_core::context::{ByteTokenizer, ContextAssembler};
    use roundhouse_core::control::{PresentedCredential, Secret};

    /// Three items, so there is a stable prefix *and* a new turn: the shape
    /// every real dispatch has and the only one where a breakpoint has a place
    /// to go.
    const SYSTEM: &str = "<|system|>you are a coding agent";
    const HISTORY: &str = "<|assistant|>I read the file.";
    const TURN: &str = "<|user|>now fix it";

    fn prompt() -> String {
        format!("{SYSTEM}{HISTORY}{TURN}")
    }

    fn boundaries() -> Vec<usize> {
        vec![SYSTEM.len(), SYSTEM.len() + HISTORY.len()]
    }

    fn quote(credential: TurnCredential, wire_protocol: WireProtocol) -> FrontierQuote {
        FrontierQuote {
            target: Target::Frontier {
                provider: "anthropic".into(),
                model: "claude-sonnet".into(),
            },
            wire_protocol,
            prompt: prompt(),
            segment_boundaries: boundaries(),
            segment_roles: Vec::new(),
            segment_items: Vec::new(),
            // No prior dispatch on these fixtures; the tests that need one set
            // it, the way they set tools.
            previous_marker: PreviousMarker::Unmarked,
            // And no declared lifetime: the TTL tests set it, so a marker
            // carrying one is never an accident of the fixture.
            cache_lifetime: CacheLifetime::Default,
            session_id: None,
            thread_id: None,
            prompt_cache_key: "sess_anthropic".into(),
            expected_output_tokens: Some(512),
            // No client declared a ceiling on these fixtures, which is what
            // every internal caller looks like; see `output_token_cap`.
            output_token_cap: None,
            // Nor any tools, for the same reason. The tests that need them set
            // them on a clone, so every other assertion here is also a control
            // for "a quote with no tools sends no `tools` key".
            tools: None,
            tool_choice: None,
            // And no dialect stamp, which is the honest answer for a quote with
            // nothing to stamp — see `FrontierQuote::tools_dialect`.
            tools_dialect: None,
            credential,
        }
    }

    /// A quote whose toolbox was declared in `dialect`.
    fn declaring(dialect: WireProtocol, tools: Value, tool_choice: Option<Value>) -> FrontierQuote {
        FrontierQuote {
            tools: Some(tools),
            tool_choice,
            tools_dialect: Some(dialect),
            ..quote(TurnCredential::Absent, SPOKEN)
        }
    }

    /// A forwarded tool declaration already carrying a default-lifetime
    /// `cache_control` marker, the shape every allowance/normalization test
    /// below builds a toolbox out of.
    fn marked_tool(name: &str) -> Value {
        json!({
            "name": name,
            "input_schema": { "type": "object" },
            "cache_control": { "type": "ephemeral" },
        })
    }

    #[tokio::test]
    async fn a_dialect_this_client_cannot_serialize_is_refused_before_a_socket_is_opened() {
        // PROBE: the catalog and the composed client disagree. Sending anyway
        // would put a Messages body on a Responses route and let the upstream
        // decide, which is a fail-open with a mis-serialized request attached.
        let client = AnthropicMessagesClient::new().unwrap();
        let Err(error) = client
            .execute(&quote(
                TurnCredential::Stored(Secret::api_key("sk-ant-AAAA").unwrap()),
                WireProtocol::OpenAiResponses,
            ))
            .await
        else {
            panic!("a dialect this client cannot serialize must be refused")
        };
        assert!(
            matches!(
                &error,
                FrontierError::UnsupportedDialect { expected, got, target }
                    if *expected == "anthropic_messages"
                        && *got == "openai_responses"
                        && target == "anthropic/claude-sonnet"
            ),
            "{error}"
        );
    }

    #[tokio::test]
    async fn no_credential_is_a_refusal_and_never_an_anonymous_request() {
        let client = AnthropicMessagesClient::new().unwrap();
        let Err(error) = client.execute(&quote(TurnCredential::Absent, SPOKEN)).await else {
            panic!("an unauthenticated dispatch must be refused, never sent")
        };
        assert!(
            matches!(&error, FrontierError::Credential(inner)
                if inner.code() == "no_credential_for_provider"),
            "{error}"
        );
    }

    #[test]
    fn the_body_blocks_the_prompt_at_its_item_boundaries_and_rejoins_byte_exactly() {
        let body =
            AnthropicMessagesClient::body(&quote(TurnCredential::Absent, SPOKEN), "claude-sonnet")
                .unwrap();

        assert_eq!(body["model"], json!("claude-sonnet"));
        assert_eq!(body["stream"], json!(true));
        // The fixture declares no client ceiling, so this is the client's own
        // default rather than the quote's 512-token pricing estimate — which it
        // was until M11.1's F1 split the two. Which number wins is pinned by
        // `the_wire_ceiling_is_the_declared_cap_and_never_the_pricing_estimate`;
        // here it is only asserted so this body stays fully described.
        assert_eq!(body["max_tokens"], json!(DEFAULT_MAX_TOKENS));

        let content = body["messages"][0]["content"]
            .as_array()
            .expect("one user message carrying blocks")
            .clone();
        assert_eq!(body["messages"][0]["role"], json!("user"));
        assert_eq!(content.len(), 3);

        // **The invariant the whole segment structure rests on.** The blocks are
        // a slicing of the one canonical render, so `turn_id_for`, the block
        // hashes and `rendered()` stay one projection. Anything else is a second
        // rendering able to disagree with the log.
        let rejoined: String = content
            .iter()
            .map(|block| block["text"].as_str().expect("a text block").to_string())
            .collect();
        assert_eq!(rejoined, prompt());

        // The breakpoint sits on the penultimate block: the stable prefix's last
        // block. On the final one it would cache this turn's own new input,
        // paying the write premium for an entry the next turn cannot read.
        assert!(content[0].get("cache_control").is_none());
        assert_eq!(
            content[1]["cache_control"],
            json!({ "type": "ephemeral" }),
            "the stable prefix must carry the only breakpoint"
        );
        assert!(content[2].get("cache_control").is_none());

        // Nothing added on this dialect, which is the point of asserting it: the
        // call is wired, and the day this catalog entry speaks Chat Completions
        // it starts adding `stream_options.include_usage` rather than silently
        // reporting nothing.
        assert!(body.get("stream_options").is_none());
    }

    /// **The outbound body names only properties the schema has**, because
    /// `CreateMessageParams` carries `additionalProperties: false` — the one
    /// place this API is strict. An extra top-level field is
    /// not ignored here the way it is on the Responses wire; it is a 400 on
    /// every turn.
    ///
    /// A whitelist read out of the pinned spec rather than a hand-typed list,
    /// because the failure this guards is somebody *adding* a field, and a
    /// deny-list of the fields we thought of would stay green while a third
    /// arrived.
    #[test]
    fn the_outbound_body_names_only_properties_the_request_schema_allows() {
        let pin = wire::pin::spec_pin();
        let schema = &pin["vocabulary"]["create_message_params"];
        let allowed = wire::pin::strings(&schema["properties"]);
        assert!(
            schema["additional_properties_false"]
                .as_bool()
                .expect("the pin records the request schema's strictness"),
            "if the request schema stops being closed this test is still correct \
             but no longer load-bearing; the pin is what says which it is"
        );

        let body =
            AnthropicMessagesClient::body(&quote(TurnCredential::Absent, SPOKEN), "claude-opus")
                .unwrap();
        for field in body.as_object().expect("the body is an object").keys() {
            assert!(
                allowed.iter().any(|property| property == field),
                "`{field}` is not a property of CreateMessageParams; the schema \
                 is closed, so a request carrying it is a 400 on every turn"
            );
        }

        // The three the schema requires, named rather than merely present in the
        // list above — this is the assertion a future edit has to argue with.
        for required in wire::pin::strings(&schema["required"]) {
            assert!(
                body.get(&required).is_some(),
                "`{required}` is required by CreateMessageParams and this body \
                 omits it"
            );
        }

        // And the field the Responses client sends that this one must not: there
        // is no session or cache-key property on this wire at all, so sending
        // one would be an unknown field on a closed schema.
        assert!(body.get("prompt_cache_key").is_none());
    }

    /// A quote whose segments are `items`, each rendered `<|role|>text` the
    /// way `Item::render` does, carrying their roles for the per-role layout.
    fn roled(items: &[(Role, &str)]) -> FrontierQuote {
        let renders: Vec<String> = items
            .iter()
            .map(|(role, text)| format!("<|{}|>{text}", role.as_str()))
            .collect();
        let mut segment_boundaries = Vec::new();
        let mut end = 0;
        for render in &renders[..renders.len() - 1] {
            end += render.len();
            segment_boundaries.push(end);
        }
        FrontierQuote {
            prompt: renders.concat(),
            segment_boundaries,
            segment_roles: items.iter().map(|(role, _)| *role).collect(),
            ..quote(TurnCredential::Absent, SPOKEN)
        }
    }

    /// The same quote with its roles dropped: today's single-message layout.
    fn unroled(quote: &FrontierQuote) -> FrontierQuote {
        FrontierQuote {
            segment_roles: Vec::new(),
            segment_items: Vec::new(),
            ..quote.clone()
        }
    }

    /// Each message's role and how many blocks it holds.
    fn message_shape(body: &Value) -> Vec<(String, usize)> {
        body["messages"]
            .as_array()
            .expect("messages")
            .iter()
            .map(|message| {
                (
                    message["role"].as_str().expect("a role").to_string(),
                    message["content"].as_array().expect("blocks").len(),
                )
            })
            .collect()
    }

    /// Every block of every message, in order.
    fn flat_blocks(body: &Value) -> Vec<Value> {
        body["messages"]
            .as_array()
            .expect("messages")
            .iter()
            .flat_map(|message| message["content"].as_array().expect("blocks").clone())
            .collect()
    }

    /// `messages` with every `cache_control` removed, so two turns can be
    /// compared on what a whole-message cache matches.
    fn messages_without_markers(body: &Value) -> Vec<Value> {
        let mut messages = body["messages"].as_array().expect("messages").clone();
        for message in &mut messages {
            for block in message["content"].as_array_mut().expect("blocks") {
                block
                    .as_object_mut()
                    .expect("a block")
                    .remove("cache_control");
            }
        }
        messages
    }

    #[test]
    fn the_per_role_layout_starts_a_message_where_the_wire_role_changes() {
        let quote = roled(&[
            (Role::Developer, "prefer small diffs"),
            (Role::User, "fix the parser"),
            (Role::Assistant, "reading it"),
            (
                Role::Assistant,
                "<tool_call id=\"c1\" name=\"grep\">{}</tool_call>",
            ),
            (Role::Tool, "3 hits"),
            (Role::User, "and the tests"),
        ]);
        let body = AnthropicMessagesClient::body(&quote, "hy4-flash").unwrap();

        assert_eq!(
            message_shape(&body),
            vec![
                ("user".to_string(), 2),
                ("assistant".to_string(), 2),
                ("user".to_string(), 2),
            ],
            "developer and tool items are user-side; consecutive same-role \
             segments share a message"
        );
        // Still a slicing of the one render: only message boundaries moved.
        let rejoined: String = flat_blocks(&body)
            .iter()
            .map(|block| block["text"].as_str().expect("a text block").to_string())
            .collect();
        assert_eq!(rejoined, quote.prompt);
        assert!(
            body.get("system").is_none(),
            "a developer item stays in place as a user-side block"
        );
    }

    /// **The property the per-role layout exists for: turn N's messages are a
    /// prefix of turn N+1's.**
    ///
    /// Some providers' prompt caches match whole messages: a request reads the
    /// cache only when the previous request's complete message list is a
    /// prefix of the new one. Tencent TokenHub's Hunyuan models (`hy4`,
    /// `hy4-flash`, Messages dialect) behave this way. Measured through a
    /// recording proxy on 2026-11-28, three turns of one agent conversation:
    ///
    /// - The single-message body: 0 cache-read tokens on turns 2 and 3,
    ///   although the text prefix was byte-identical.
    /// - The same blocks, same text, same order, split into one message per
    ///   run of the same wire role: 12544 and 13312 cache-read tokens on
    ///   turns 2 and 3 for hy4-flash, 12608 and 13248 for hy4. In those
    ///   three turns the models still answered with real `tool_use` blocks
    ///   and copied none of the transcript markup.
    /// - The moving `cache_control` markers did not prevent the hit, which is
    ///   why they are set aside here.
    /// - The document in `system` with one growing user message: 0 hits. No
    ///   `system` field and real alternating messages: hits.
    ///
    /// A real agent task cost 2.2x (hy4-flash) and 1.8x (hy4) more through
    /// roundhouse than direct for this reason alone.
    ///
    /// **The layout fixes the cache, not the tool calls.** Both layouts show
    /// an earlier tool call to the model as text. One hy4 request, sent 30
    /// times per layout on 2026-11-29, came back with a malformed tool call
    /// 15 times on the single layout and 24 times on this one: a required
    /// key missing, the provider's own `<arg_key:...>` markup inside the
    /// input, or input that was not JSON. With real `tool_use` and
    /// `tool_result` blocks it came back malformed 0 times, and hy4-flash
    /// never did in any layout. A green run of this test says a
    /// whole-message cache can hit. It says nothing about what a model does
    /// with the text. The `tool_blocks` layout sends those blocks; see
    /// `a_tool_blocks_turn_is_a_message_prefix_of_the_next_turn`.
    #[test]
    fn a_per_role_turn_is_a_message_prefix_of_the_next_turn() {
        let turn1 = [
            (Role::System, "you are a coding agent"),
            (Role::User, "fix the parser"),
            (
                Role::Assistant,
                "<tool_call id=\"c1\" name=\"grep\">{}</tool_call>",
            ),
            (Role::Tool, "3 hits"),
        ];
        let mut turn2 = turn1.to_vec();
        turn2.push((Role::Assistant, "found it in lexer.rs"));
        turn2.push((Role::User, "now add a test"));
        let (turn1, turn2) = (roled(&turn1), roled(&turn2));
        assert!(
            turn2.prompt.starts_with(&turn1.prompt),
            "the fixture's premise: one conversation, appended to"
        );

        let first =
            messages_without_markers(&AnthropicMessagesClient::body(&turn1, "hy4-flash").unwrap());
        let second =
            messages_without_markers(&AnthropicMessagesClient::body(&turn2, "hy4-flash").unwrap());
        assert!(
            second.len() > first.len() && second[..first.len()] == first[..],
            "turn 1's messages must be element-for-element a prefix of turn 2's, \
             or a provider that caches whole messages reads nothing:\n\
             turn 1: {first:#?}\nturn 2: {second:#?}"
        );

        // CONTROL: the single layout does not have this property, so the
        // assertion above is about the layout and not true of any body.
        let first = messages_without_markers(
            &AnthropicMessagesClient::body(&unroled(&turn1), "hy4-flash").unwrap(),
        );
        let second = messages_without_markers(
            &AnthropicMessagesClient::body(&unroled(&turn2), "hy4-flash").unwrap(),
        );
        assert_eq!((first.len(), second.len()), (1, 1));
        assert_ne!(
            first[0], second[0],
            "one growing message is never a whole-message prefix of the next"
        );
    }

    /// **Markers are placed over the flat block sequence, not per message.**
    /// The same block carries the same `cache_control` in both layouts, so
    /// the placement the ledger records means the same thing either way.
    #[test]
    fn the_per_role_layout_moves_no_cache_marker() {
        // Twenty-six items and a previous marker at block 4, so the body
        // carries both the penultimate marker and the reach-back one.
        let texts: Vec<String> = (0..26).map(|index| format!("item {index}")).collect();
        let items: Vec<(Role, &str)> = texts
            .iter()
            .enumerate()
            .map(|(index, text)| {
                let role = match index {
                    0 => Role::System,
                    25 => Role::User,
                    odd if odd % 2 == 1 => Role::Assistant,
                    _ => Role::Tool,
                };
                (role, text.as_str())
            })
            .collect();
        let quote = FrontierQuote {
            previous_marker: PreviousMarker::Block(4),
            ..roled(&items)
        };

        let per_role = AnthropicMessagesClient::body(&quote, "hy4-flash").unwrap();
        let single = AnthropicMessagesClient::body(&unroled(&quote), "hy4-flash").unwrap();
        assert!(
            message_shape(&per_role).len() > 1,
            "the per-role layout applied, so this compares two layouts"
        );

        let markers = |body: &Value| -> Vec<(usize, Value)> {
            flat_blocks(body)
                .into_iter()
                .enumerate()
                .filter_map(|(index, block)| {
                    block
                        .get("cache_control")
                        .cloned()
                        .map(|marker| (index, marker))
                })
                .collect()
        };
        assert_eq!(markers(&single).len(), 2, "both markers are placed");
        assert_eq!(markers(&per_role), markers(&single));
        assert_eq!(flat_blocks(&per_role), flat_blocks(&single));
    }

    /// **The per-role layout applies only between two user-side ends.** The
    /// Messages API wants the first message to be a user message, and a
    /// trailing assistant message is a prefill some models refuse. Either
    /// way the body falls back to today's one user message.
    #[test]
    fn a_conversation_with_an_assistant_end_or_no_roles_falls_back_to_one_message() {
        let leading = roled(&[
            (Role::Assistant, "hello"),
            (Role::User, "fix it"),
            (Role::Assistant, "done"),
            (Role::User, "thanks"),
        ]);
        let trailing = roled(&[
            (Role::User, "fix it"),
            (Role::Assistant, "done"),
            (Role::User, "thanks"),
            (Role::Assistant, "you're welcome"),
        ]);
        for quote in [&leading, &trailing] {
            let body = AnthropicMessagesClient::body(quote, "hy4-flash").unwrap();
            assert_eq!(
                serde_json::to_string(&body).unwrap(),
                serde_json::to_string(
                    &AnthropicMessagesClient::body(&unroled(quote), "hy4-flash").unwrap()
                )
                .unwrap(),
                "roles {:?} must fall back to the single-message body",
                quote.segment_roles
            );
            assert_eq!(message_shape(&body), vec![("user".to_string(), 4)]);
        }

        // Empty roles: today's body, spelled out.
        let body =
            AnthropicMessagesClient::body(&quote(TurnCredential::Absent, SPOKEN), "claude-sonnet")
                .unwrap();
        assert_eq!(
            serde_json::to_string(&body["messages"]).unwrap(),
            serde_json::to_string(&json!([{
                "role": "user",
                "content": [
                    { "type": "text", "text": SYSTEM },
                    { "type": "text", "text": HISTORY, "cache_control": { "type": "ephemeral" } },
                    { "type": "text", "text": TURN },
                ],
            }]))
            .unwrap()
        );
    }

    #[test]
    fn roles_that_do_not_describe_the_segments_are_refused_not_guessed() {
        // PROBE: one role short and one too many. Grouping on either would put
        // an item's text under its neighbour's role.
        let base = roled(&[(Role::User, "a"), (Role::Assistant, "b"), (Role::User, "c")]);
        for bad in [
            vec![Role::User, Role::Assistant],
            vec![Role::User, Role::Assistant, Role::User, Role::User],
        ] {
            let quote = FrontierQuote {
                segment_roles: bad.clone(),
                ..base.clone()
            };
            let error = AnthropicMessagesClient::body(&quote, "hy4-flash")
                .expect_err(&format!("{bad:?} must be refused"));
            assert!(
                matches!(error, FrontierError::MalformedQuote(_)),
                "{error} for {bad:?}"
            );
            assert!(
                matches!(
                    quote.marker_placement(),
                    Err(FrontierError::MalformedQuote(_))
                ),
                "a request that is never sent has no placement to record"
            );
        }

        // CONTROL: the matching list is accepted.
        assert!(AnthropicMessagesClient::body(&base, "hy4-flash").is_ok());
    }

    /// The per-role sibling of
    /// `the_outbound_body_names_only_properties_the_request_schema_allows`:
    /// splitting into messages must add no top-level field, and each message
    /// carries only a role the API has and its content.
    #[test]
    fn a_per_role_body_names_only_properties_the_request_schema_allows() {
        let pin = wire::pin::spec_pin();
        let schema = &pin["vocabulary"]["create_message_params"];
        let allowed = wire::pin::strings(&schema["properties"]);

        let body = AnthropicMessagesClient::body(
            &roled(&[
                (Role::System, "be brief"),
                (Role::User, "fix it"),
                (Role::Assistant, "done"),
                (Role::User, "thanks"),
            ]),
            "hy4-flash",
        )
        .unwrap();
        for field in body.as_object().expect("the body is an object").keys() {
            assert!(
                allowed.iter().any(|property| property == field),
                "`{field}` is not a property of CreateMessageParams"
            );
        }
        for required in wire::pin::strings(&schema["required"]) {
            assert!(body.get(&required).is_some(), "`{required}` is required");
        }

        let messages = body["messages"].as_array().expect("messages");
        assert!(messages.len() > 1, "the per-role layout applied");
        for message in messages {
            let keys: Vec<&String> = message.as_object().expect("a message").keys().collect();
            assert_eq!(keys.len(), 2, "only role and content: {message}");
            assert!(
                ["user", "assistant"].contains(&message["role"].as_str().unwrap_or("")),
                "{message}"
            );
            assert!(message["content"].is_array());
        }
    }

    fn said(role: Role, text: &str) -> Item {
        Item {
            role,
            content: ItemContent::Text { text: text.into() },
            response_id: None,
        }
    }

    fn answered(call_id: &str, output: &str) -> Item {
        Item {
            role: Role::Tool,
            content: ItemContent::ToolResult {
                call_id: call_id.into(),
                output: output.into(),
            },
            response_id: None,
        }
    }

    /// A tool-blocks quote over `items`. Prompt and boundaries come from the
    /// assembler the engine uses, so no offset is counted by hand.
    fn tool_blocks(items: &[Item]) -> FrontierQuote {
        let mut assembler = ContextAssembler::new(ByteTokenizer, 16);
        for item in items {
            assembler.push(item.clone());
        }
        let (prompt, segment_boundaries) = assembler.rendered_with_boundaries();
        FrontierQuote {
            prompt,
            segment_boundaries,
            segment_items: assembler.items().to_vec(),
            ..quote(TurnCredential::Absent, SPOKEN)
        }
    }

    /// The same log as the per-role layout sends it.
    fn as_per_role(quote: &FrontierQuote) -> FrontierQuote {
        FrontierQuote {
            segment_roles: quote.segment_items.iter().map(|item| item.role).collect(),
            segment_items: Vec::new(),
            ..quote.clone()
        }
    }

    /// Developer and user text, an answer, a call, its result, a new request.
    fn grep_log() -> Vec<Item> {
        vec![
            said(Role::Developer, "prefer small diffs"),
            said(Role::User, "fix the parser"),
            said(Role::Assistant, "reading it"),
            Item::tool_call("call_1", "grep", r#"{"pattern":"lex"}"#),
            answered("call_1", "3 hits"),
            said(Role::User, "and the tests"),
        ]
    }

    fn block_types(body: &Value) -> Vec<String> {
        flat_blocks(body)
            .iter()
            .map(|block| block["type"].as_str().expect("a typed block").to_string())
            .collect()
    }

    #[test]
    fn the_tool_blocks_layout_sends_a_tool_call_and_its_result_as_real_blocks() {
        let quote = tool_blocks(&grep_log());
        let segments = quote.segments().expect("the assembler's own boundaries");
        let body = AnthropicMessagesClient::body(&quote, "hy4").unwrap();

        assert_eq!(
            Value::Array(messages_without_markers(&body)),
            json!([
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": segments[0] },
                        { "type": "text", "text": segments[1] },
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        { "type": "text", "text": segments[2] },
                        {
                            "type": "tool_use",
                            "id": "call_1",
                            "name": "grep",
                            "input": { "pattern": "lex" },
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_1",
                            "content": "3 hits",
                            "is_error": false,
                        },
                        { "type": "text", "text": segments[5] },
                    ],
                },
            ]),
            "only the call and the result change form; every other block is \
             its canonical slice, `<|role|>` tag included"
        );
        assert!(
            body.get("system").is_none(),
            "a developer item stays in place"
        );
    }

    /// **A tool-blocks turn is a message prefix of the next turn**, the
    /// property `a_per_role_turn_is_a_message_prefix_of_the_next_turn` pins
    /// for the per-role layout. The tool blocks must keep it, or this layout
    /// buys correct tool calls with the cache.
    ///
    /// Why this layout exists. Measured on Tencent TokenHub, model `hy4`,
    /// 2026-11-29: one recorded request (5 messages, about 13,400 input
    /// tokens, three earlier tool calls in the history) sent 30 times per
    /// layout, streamed, default sampling. The answer held a malformed tool
    /// call (input not a JSON object, a required key missing, a key the
    /// schema does not name, or provider markup such as `<arg_key:...>`
    /// inside the input) in 15 of 30 answers on `single`, in 24 of 30 on
    /// `per_role`, and in 0 of 30 when the earlier tool calls and tool
    /// results were sent as real `tool_use` and `tool_result` blocks and
    /// every other block was left exactly as `per_role` sends it. The cache
    /// still read: 13,184 tokens from the second request on, against 13,376
    /// on `per_role`. `hy4-flash` wrote no malformed call in any layout (10
    /// answers each). So the text form of an earlier tool call is what
    /// breaks the next tool call on `hy4`, and replacing only those two
    /// block kinds removes the fault.
    #[test]
    fn a_tool_blocks_turn_is_a_message_prefix_of_the_next_turn() {
        let mut log = vec![
            Item::system_text("you are a coding agent"),
            said(Role::User, "fix the parser"),
            Item::tool_call("call_1", "grep", r#"{"pattern":"lex"}"#),
            answered("call_1", "3 hits"),
        ];
        let turn1 = tool_blocks(&log);
        log.push(said(Role::Assistant, "found it in lexer.rs"));
        log.push(Item::tool_call(
            "call_2",
            "edit",
            r#"{"path":"lexer.rs","text":"fixed"}"#,
        ));
        log.push(answered("call_2", "ok"));
        log.push(said(Role::User, "now add a test"));
        let turn2 = tool_blocks(&log);

        let first = AnthropicMessagesClient::body(&turn1, "hy4").unwrap();
        let second = AnthropicMessagesClient::body(&turn2, "hy4").unwrap();
        for body in [&first, &second] {
            let types = block_types(body);
            assert!(
                types.iter().any(|kind| kind == "tool_use")
                    && types.iter().any(|kind| kind == "tool_result"),
                "the tool-blocks layout applied, so this is about it: {types:?}"
            );
        }
        let (first, second) = (
            messages_without_markers(&first),
            messages_without_markers(&second),
        );
        assert!(
            second.len() > first.len() && second[..first.len()] == first[..],
            "turn 1's messages must be element-for-element a prefix of turn 2's, \
             or a provider that caches whole messages reads nothing:\n\
             turn 1: {first:#?}\nturn 2: {second:#?}"
        );
    }

    /// **Markers ride the same flat index whatever the block's type.** The
    /// ledger records one placement for both layouts, so a marker that moved
    /// when its block became a `tool_use` or a `tool_result` would make the
    /// record name a block the request did not mark.
    #[test]
    fn the_tool_blocks_layout_moves_no_cache_marker() {
        // Calls at odd indices, each answered at the next. Twenty-six items
        // put a `tool_result` at the penultimate index; twenty-five put a
        // `tool_use` there; twenty-five plus an assistant answer and a user
        // request put a plain text block there, in a body that still holds
        // tool blocks. A previous marker 22 blocks back adds the reach-back.
        let log = |len: usize, last_user: bool| -> Vec<Item> {
            (0..len)
                .map(|index| match index {
                    0 => Item::system_text("you are a coding agent"),
                    last if last_user && last == len - 1 => said(Role::User, "go on"),
                    odd if odd % 2 == 1 => Item::tool_call(
                        format!("call_{odd}"),
                        "grep",
                        format!(r#"{{"pattern":"p{odd}"}}"#),
                    ),
                    even => answered(&format!("call_{}", even - 1), "1 hit"),
                })
                .collect()
        };
        let mut text_penultimate = log(25, false);
        text_penultimate.push(said(Role::Assistant, "found it"));
        text_penultimate.push(said(Role::User, "go on"));
        for (items, penultimate) in [
            (log(26, true), "tool_result"),
            (log(25, false), "tool_use"),
            (text_penultimate, "text"),
        ] {
            let quote = FrontierQuote {
                previous_marker: PreviousMarker::Block(items.len() - 22),
                ..tool_blocks(&items)
            };
            let tool = AnthropicMessagesClient::body(&quote, "hy4").unwrap();
            let single = AnthropicMessagesClient::body(&unroled(&quote), "hy4").unwrap();

            let markers = |body: &Value| -> Vec<(usize, Value)> {
                flat_blocks(body)
                    .into_iter()
                    .enumerate()
                    .filter_map(|(index, block)| {
                        block
                            .get("cache_control")
                            .cloned()
                            .map(|marker| (index, marker))
                    })
                    .collect()
            };
            assert_eq!(markers(&single).len(), 2, "both markers are placed");
            assert_eq!(markers(&tool), markers(&single));
            let types = block_types(&tool);
            assert_eq!(
                types[items.len() - 2],
                penultimate,
                "the marked penultimate block keeps its type: {types:?}"
            );
            assert_eq!(
                quote.marker_placement().unwrap(),
                unroled(&quote).marker_placement().unwrap()
            );
        }
    }

    /// **A conversation the wire cannot carry as tool blocks goes out as the
    /// per-role text, whole.** Never a mix: a call sent as a real block with
    /// its result as text, or the reverse, is a pairing the API rejects.
    #[test]
    fn a_conversation_the_tool_blocks_layout_cannot_say_falls_back_to_text() {
        let cases: Vec<(&str, Vec<Item>)> = vec![
            (
                "arguments that are not a JSON object",
                vec![
                    said(Role::User, "fix it"),
                    Item::tool_call("call_1", "grep", r#"["lex"]"#),
                    answered("call_1", "3 hits"),
                    said(Role::User, "thanks"),
                ],
            ),
            (
                "an id with a character outside [A-Za-z0-9_-]",
                vec![
                    said(Role::User, "fix it"),
                    Item::tool_call("call.1", "grep", r#"{"pattern":"lex"}"#),
                    answered("call.1", "3 hits"),
                    said(Role::User, "thanks"),
                ],
            ),
            (
                "an empty id",
                vec![
                    said(Role::User, "fix it"),
                    Item::tool_call("", "grep", r#"{"pattern":"lex"}"#),
                    answered("", "3 hits"),
                    said(Role::User, "thanks"),
                ],
            ),
            // The result is alone on purpose: with its call present, the
            // unanswered-call rule would refuse the log and hide whether a
            // result in an assistant message is refused by itself.
            (
                "a result in an assistant message",
                vec![
                    said(Role::User, "fix it"),
                    Item {
                        role: Role::Assistant,
                        ..answered("call_1", "3 hits")
                    },
                    said(Role::User, "thanks"),
                ],
            ),
            (
                "two calls with the same id",
                vec![
                    said(Role::User, "fix it"),
                    Item::tool_call("call_1", "grep", r#"{"pattern":"lex"}"#),
                    Item::tool_call("call_1", "grep", r#"{"pattern":"parse"}"#),
                    answered("call_1", "3 hits"),
                    answered("call_1", "5 hits"),
                    said(Role::User, "thanks"),
                ],
            ),
            (
                "a call with no result",
                vec![
                    said(Role::User, "fix it"),
                    Item::tool_call("call_1", "grep", r#"{"pattern":"lex"}"#),
                    said(Role::User, "never mind"),
                ],
            ),
            (
                "a result with no call",
                vec![
                    said(Role::User, "fix it"),
                    said(Role::Assistant, "on it"),
                    answered("call_9", "3 hits"),
                    said(Role::User, "thanks"),
                ],
            ),
            (
                "a result that is not first in its message",
                vec![
                    said(Role::User, "fix it"),
                    Item::tool_call("call_1", "grep", r#"{"pattern":"lex"}"#),
                    said(Role::User, "wait"),
                    answered("call_1", "3 hits"),
                ],
            ),
            (
                "a call in a user message",
                vec![
                    said(Role::User, "fix it"),
                    Item {
                        role: Role::User,
                        ..Item::tool_call("call_1", "grep", r#"{"pattern":"lex"}"#)
                    },
                    said(Role::Assistant, "on it"),
                    said(Role::User, "thanks"),
                ],
            ),
        ];
        for (case, items) in cases {
            let quote = tool_blocks(&items);
            let body = AnthropicMessagesClient::body(&quote, "hy4").unwrap();
            let per_role = AnthropicMessagesClient::body(&as_per_role(&quote), "hy4").unwrap();
            assert!(
                message_shape(&per_role).len() > 1,
                "{case}: the per-role layout applies to this log"
            );
            assert_eq!(
                serde_json::to_string(&body).unwrap(),
                serde_json::to_string(&per_role).unwrap(),
                "{case}: must fall back to the per-role body"
            );
        }

        // An assistant end: the one-message body, as for the per-role layout.
        let quote = tool_blocks(&[
            said(Role::User, "fix it"),
            Item::tool_call("call_1", "grep", r#"{"pattern":"lex"}"#),
            answered("call_1", "3 hits"),
            said(Role::Assistant, "done"),
        ]);
        let body = AnthropicMessagesClient::body(&quote, "hy4").unwrap();
        assert_eq!(
            serde_json::to_string(&body).unwrap(),
            serde_json::to_string(&AnthropicMessagesClient::body(&unroled(&quote), "hy4").unwrap())
                .unwrap()
        );
        assert_eq!(message_shape(&body), vec![("user".to_string(), 4)]);
    }

    /// **Items that do not render to the segments are refused, not guessed.**
    /// The turn id and the block hashes were computed over the render, so a
    /// block built from an item whose render differs would be a second
    /// rendering the log never saw.
    ///
    /// Only the last segment may be longer than its item: the handoff note is
    /// appended there. On any earlier segment the extra bytes of a tool item
    /// would be dropped without a word, so an item that renders to only the
    /// start of an earlier segment is refused too.
    #[test]
    fn items_that_do_not_render_to_the_segments_are_refused_not_guessed() {
        let base = tool_blocks(&grep_log());
        let mut short = base.segment_items.clone();
        short.pop();
        let mut long = base.segment_items.clone();
        long.push(said(Role::User, "extra"));
        let mut changed_call = base.segment_items.clone();
        changed_call[3] = Item::tool_call("call_1", "grep", r#"{"pattern":"lexer"}"#);
        let mut changed_last = base.segment_items.clone();
        changed_last[5] = said(Role::User, "and the docs");
        let mut earlier_prefix = base.segment_items.clone();
        earlier_prefix[1] = said(Role::User, "fix the pars");

        let mut cases: Vec<(&str, FrontierQuote)> = [
            ("one item short", short),
            ("one item too many", long),
            ("a call whose render differs", changed_call),
            ("a last item whose render differs", changed_last),
            (
                "an earlier item that renders to only the start of its segment",
                earlier_prefix,
            ),
        ]
        .into_iter()
        .map(|(case, items)| {
            (
                case,
                FrontierQuote {
                    segment_items: items,
                    ..base.clone()
                },
            )
        })
        .collect();
        cases.push((
            "roles and items both set",
            FrontierQuote {
                segment_roles: base.segment_items.iter().map(|item| item.role).collect(),
                ..base.clone()
            },
        ));
        for (case, quote) in cases {
            let error = AnthropicMessagesClient::body(&quote, "hy4")
                .expect_err(&format!("{case} must be refused"));
            assert!(
                matches!(error, FrontierError::MalformedQuote(_)),
                "{case}: {error}"
            );
            assert!(
                matches!(
                    quote.marker_placement(),
                    Err(FrontierError::MalformedQuote(_))
                ),
                "{case}: a request that is never sent has no placement to record"
            );
        }

        // CONTROL: the matching items are accepted.
        assert!(AnthropicMessagesClient::body(&base, "hy4").is_ok());
    }

    /// **A handoff note after a tool result is its own text block.** The
    /// engine appends the note to the end of the prompt, so it lands in the
    /// last segment. When that segment is a `tool_result` the note would be
    /// lost unless it goes out beside it.
    #[test]
    fn a_handoff_note_after_a_tool_result_goes_out_as_its_own_text_block() {
        let quote = tool_blocks(&[
            said(Role::User, "fix it"),
            Item::tool_call("call_1", "grep", r#"{"pattern":"lex"}"#),
            answered("call_1", "3 hits"),
        ]);
        let rendered = quote.prompt.clone();
        let quote = FrontierQuote {
            prompt: roundhouse_core::validate::append_handoff_note(
                rendered.clone(),
                "the local model could not finish",
            ),
            ..quote
        };
        let note = &quote.prompt[rendered.len()..];
        assert!(
            !note.is_empty(),
            "the fixture's premise: a note was appended"
        );

        let body = AnthropicMessagesClient::body(&quote, "hy4").unwrap();
        let messages = messages_without_markers(&body);
        assert_eq!(
            messages.last().expect("messages")["content"],
            json!([
                {
                    "type": "tool_result",
                    "tool_use_id": "call_1",
                    "content": "3 hits",
                    "is_error": false,
                },
                { "type": "text", "text": note },
            ]),
            "the note must ride the last message, after the result"
        );

        // A text item last: the note stays inside its slice, as today.
        let quote = tool_blocks(&[
            said(Role::User, "fix it"),
            Item::tool_call("call_1", "grep", r#"{"pattern":"lex"}"#),
            answered("call_1", "3 hits"),
            said(Role::User, "go on"),
        ]);
        let last_render = quote.segment_items[3].render();
        let quote = FrontierQuote {
            prompt: roundhouse_core::validate::append_handoff_note(
                quote.prompt.clone(),
                "the local model could not finish",
            ),
            ..quote
        };
        let body = AnthropicMessagesClient::body(&quote, "hy4").unwrap();
        let last = flat_blocks(&body).last().cloned().expect("blocks");
        assert_eq!(last["type"], "text");
        let text = last["text"].as_str().expect("text");
        assert!(text.starts_with(&last_render) && text.len() > last_render.len());
        assert!(quote.prompt.ends_with(text));
    }

    /// The tool-blocks sibling of
    /// `a_per_role_body_names_only_properties_the_request_schema_allows`.
    #[test]
    fn a_tool_blocks_body_names_only_properties_the_request_schema_allows() {
        let pin = wire::pin::spec_pin();
        let schema = &pin["vocabulary"]["create_message_params"];
        let allowed = wire::pin::strings(&schema["properties"]);

        let body = AnthropicMessagesClient::body(&tool_blocks(&grep_log()), "hy4").unwrap();
        for field in body.as_object().expect("the body is an object").keys() {
            assert!(
                allowed.iter().any(|property| property == field),
                "`{field}` is not a property of CreateMessageParams"
            );
        }
        for required in wire::pin::strings(&schema["required"]) {
            assert!(body.get(&required).is_some(), "`{required}` is required");
        }

        let messages = body["messages"].as_array().expect("messages");
        for message in messages {
            let keys: Vec<&String> = message.as_object().expect("a message").keys().collect();
            assert_eq!(keys.len(), 2, "only role and content: {message}");
            assert!(
                ["user", "assistant"].contains(&message["role"].as_str().unwrap_or("")),
                "{message}"
            );
        }
        let types = block_types(&body);
        for kind in &types {
            assert!(
                ["text", "tool_use", "tool_result"].contains(&kind.as_str()),
                "`{kind}` is not a block this layout sends"
            );
        }
        assert!(
            types.iter().any(|kind| kind == "tool_use")
                && types.iter().any(|kind| kind == "tool_result"),
            "the tool-blocks layout applied: {types:?}"
        );
    }

    /// **The client's tools ride out byte-for-byte, and only when it sent
    /// some.**
    ///
    /// The payload is deliberately hostile to a re-encoding: a nested
    /// `input_schema` this build models nowhere, a `cache_control` breakpoint of
    /// the client's own on the last tool (which is how Claude Code caches its
    /// twenty-four-tool preamble — dropping it costs the discount on the largest
    /// stable block in the request), a server-tool `type` this build has never
    /// named, and a `tool_choice` that is an object rather than a string. A
    /// typed projection would have quietly dropped at least the last two, and a
    /// model told about a smaller toolbox than the client has fails in the one
    /// way nobody debugs: the client's tools simply stop being offered.
    #[test]
    fn the_clients_tools_and_tool_choice_travel_verbatim_or_not_at_all() {
        let tools = json!([
            {
                "name": "Grep",
                "description": "search",
                "input_schema": {
                    "type": "object",
                    "properties": { "pattern": { "type": "string" } },
                    "required": ["pattern"],
                },
            },
            // A server tool: named by `type`, carrying no schema, and modelled
            // by nothing in this crate.
            { "type": "web_search_20250305", "name": "web_search", "max_uses": 5 },
            {
                "name": "Read",
                "input_schema": { "type": "object" },
                // The client's own breakpoint, on the last tool: the boundary
                // that caches the whole tool preamble.
                "cache_control": { "type": "ephemeral" },
            },
        ]);
        let tool_choice = json!({ "type": "auto", "disable_parallel_tool_use": false });

        // Declared *in this dialect*, which is what makes "verbatim" the
        // contract here: a surface that spoke another dialect gets a faithful
        // restatement instead, pinned by
        // `a_responses_shaped_toolbox_is_restated_in_this_dialect_before_it_is_sent`.
        let with_tools = declaring(SPOKEN, tools.clone(), Some(tool_choice.clone()));
        let body = AnthropicMessagesClient::body(&with_tools, "claude-sonnet").unwrap();

        assert_eq!(body["tools"], tools, "the client's bytes, unmodified");
        assert_eq!(body["tool_choice"], tool_choice);

        // And they are properties the *pinned* schema allows, which is what says
        // forwarding them cannot 400 on a closed request schema. Read from the
        // pin rather than asserted from memory, so the day upstream renames one
        // this goes red instead of every turn doing so.
        let allowed = wire::pin::strings(
            &wire::pin::spec_pin()["vocabulary"]["create_message_params"]["properties"],
        );
        for field in ["tools", "tool_choice"] {
            assert!(
                allowed.iter().any(|property| property == field),
                "`{field}` is not a property of CreateMessageParams in the pinned \
                 spec, so forwarding it is a 400 on every tool-using turn"
            );
        }

        // CONTROL: a quote with nothing declared sends no key at all, rather
        // than a `null`. `"tools": null` is not a value the closed schema
        // accepts, so a defaulted `null` would 400 every internal turn — the
        // judge, the validate loop, an MCP call — none of which has tools.
        let bare =
            AnthropicMessagesClient::body(&quote(TurnCredential::Absent, SPOKEN), "claude-sonnet")
                .unwrap();
        assert!(bare.get("tools").is_none());
        assert!(bare.get("tool_choice").is_none());

        // A choice without tools is forwarded as sent, not suppressed: the
        // upstream refuses it with a message naming the field, which is a better
        // answer than this client silently deciding the request was malformed.
        let choice_only = FrontierQuote {
            tool_choice: Some(tool_choice.clone()),
            tools_dialect: Some(SPOKEN),
            ..quote(TurnCredential::Absent, SPOKEN)
        };
        let body = AnthropicMessagesClient::body(&choice_only, "claude-sonnet").unwrap();
        assert_eq!(body["tool_choice"], tool_choice);
        assert!(body.get("tools").is_none());
    }

    /// **F1, this client's half: a toolbox declared on the *other* dialect is
    /// restated before it is sent, never forwarded and never thinned.**
    ///
    /// The scenario is a codex client — which speaks the Responses wire — on a
    /// deployment whose cheapest capable target is an `anthropic_messages`
    /// entry. Routing picks that target on price with no read of the declaring
    /// surface, so the Responses spelling arrives here; `type: "function"` and
    /// `parameters` are properties the Messages request schema does not have,
    /// and its schema is closed (`additionalProperties: false`), so forwarding
    /// them is a 400 on every tool-using turn.
    ///
    /// The whole seam is [`FrontierQuote::tools_for`], which has its own
    /// exhaustive tests; what this asserts is that the *body* goes through it.
    #[test]
    fn a_responses_shaped_toolbox_is_restated_in_this_dialect_before_it_is_sent() {
        let responses_shaped = json!([{
            "type": "function",
            "name": "Grep",
            "description": "search",
            "strict": true,
            "parameters": { "type": "object", "properties": { "pattern": { "type": "string" } } },
        }]);
        let body = AnthropicMessagesClient::body(
            &declaring(
                WireProtocol::OpenAiResponses,
                responses_shaped.clone(),
                Some(json!("required")),
            ),
            "claude-sonnet",
        )
        .expect("a plain function tool restates faithfully");

        assert_eq!(
            body["tools"],
            json!([{
                "name": "Grep",
                "description": "search",
                "input_schema": {
                    "type": "object",
                    "properties": { "pattern": { "type": "string" } },
                },
            }]),
            "the Messages schema is closed, so `type` and `parameters` are a 400 \
             rather than fields an upstream ignores"
        );
        assert_eq!(body["tool_choice"], json!({ "type": "any" }));
        assert_ne!(
            body["tools"], responses_shaped,
            "and it is emphatically not what the client sent"
        );

        // PROBE: a Responses tool with no Messages spelling at all. Refused
        // here, before a socket, naming the tool and both dialects -- the
        // alternatives being a 400 the client cannot read or a toolbox quietly
        // one entry shorter than the one it declared.
        let error = AnthropicMessagesClient::body(
            &declaring(
                WireProtocol::OpenAiResponses,
                json!([{ "type": "custom", "name": "apply_patch",
                         "format": { "type": "grammar" } }]),
                None,
            ),
            "claude-sonnet",
        )
        .expect_err("a freeform tool has no Messages spelling");
        assert!(
            matches!(&error, FrontierError::UntranslatableTools { tool, from, to }
                if tool == "apply_patch"
                    && *from == "openai_responses"
                    && *to == "anthropic_messages"),
            "{error}"
        );
    }

    /// **The forwarded tools' own breakpoints count against Anthropic's cap,
    /// and this client yields rather than 400s.**
    ///
    /// Four `cache_control` markers is the documented maximum for one request.
    /// The tools are forwarded verbatim *including* their breakpoints, so a
    /// client that has spent the allowance leaves no room for the block
    /// breakpoint this client adds — and a fifth marker is a 400 that costs the
    /// whole turn, where skipping ours costs a prefix discount we can take again
    /// next turn while the tools' own breakpoint still warms the provider cache.
    #[test]
    fn a_toolbox_that_has_spent_the_breakpoint_allowance_costs_the_prefix_marker_not_the_turn() {
        let block_breakpoints = |body: &Value| {
            body["messages"][0]["content"]
                .as_array()
                .expect("blocks")
                .iter()
                .filter(|block| block.get("cache_control").is_some())
                .count()
        };

        // CONTROL: three of the four spent leaves room for ours, so the marker
        // is still placed -- which is what proves the assertion below is about
        // the count and not about tools suppressing the breakpoint at all.
        let three = declaring(
            SPOKEN,
            json!([marked_tool("A"), marked_tool("B"), marked_tool("C")]),
            None,
        );
        let body = AnthropicMessagesClient::body(&three, "claude-sonnet").unwrap();
        assert_eq!(block_breakpoints(&body), 1);
        assert_eq!(
            body["tools"],
            json!([marked_tool("A"), marked_tool("B"), marked_tool("C")]),
            "the client's breakpoints ride out untouched either way"
        );

        // PROBE: the fourth is the client's, so ours would be the fifth.
        let four = declaring(
            SPOKEN,
            json!([
                marked_tool("A"),
                marked_tool("B"),
                marked_tool("C"),
                marked_tool("D")
            ]),
            None,
        );
        let body = AnthropicMessagesClient::body(&four, "claude-sonnet").unwrap();
        assert_eq!(
            block_breakpoints(&body),
            0,
            "a fifth `cache_control` in one request is a 400; the tools' four \
             still warm the provider cache and ours can be taken next turn"
        );
        assert_eq!(
            body["tools"],
            json!([
                marked_tool("A"),
                marked_tool("B"),
                marked_tool("C"),
                marked_tool("D")
            ]),
            "yielding must not mean editing the client's toolbox"
        );

        // A tool whose *description* merely mentions the field is an ordinary
        // tool: counting by text rather than by structure would drop the prefix
        // marker on every turn for a substring in a doc string.
        let prose = declaring(
            SPOKEN,
            json!([
                marked_tool("A"),
                marked_tool("B"),
                marked_tool("C"),
                { "name": "D", "description": "set cache_control on the block",
                  "input_schema": { "type": "object" } },
            ]),
            None,
        );
        let body = AnthropicMessagesClient::body(&prose, "claude-sonnet").unwrap();
        assert_eq!(block_breakpoints(&body), 1);
    }

    #[test]
    fn a_segment_structure_that_does_not_describe_the_prompt_is_refused_not_guessed() {
        // PROBE: each way a boundary list can be wrong. Slicing on any of them
        // would either panic or send the model a differently-cut prompt than the
        // one the turn was priced and hashed on — and the second is the silent
        // one.
        for bad in [
            vec![9_999],                                      // past the end
            vec![SYSTEM.len() + HISTORY.len(), SYSTEM.len()], // out of order
            vec![SYSTEM.len(), SYSTEM.len()],                 // an empty segment
            vec![0],                                          // an empty first block
            vec![prompt().len()],                             // an empty last block
        ] {
            let mut quote = quote(TurnCredential::Absent, SPOKEN);
            quote.segment_boundaries = bad.clone();
            let error = AnthropicMessagesClient::body(&quote, "claude-sonnet")
                .expect_err(&format!("{bad:?} must be refused"));
            assert!(
                matches!(error, FrontierError::MalformedQuote(_)),
                "{error} for {bad:?}"
            );
        }

        // CONTROL: the well-formed list from the same helper is accepted, so the
        // assertions above are about the boundaries and not about the check
        // refusing everything.
        assert!(
            AnthropicMessagesClient::body(&quote(TurnCredential::Absent, SPOKEN), "claude-sonnet")
                .is_ok()
        );
    }

    #[test]
    fn max_tokens_is_always_sent_because_the_schema_requires_it() {
        let mut quote = quote(TurnCredential::Absent, SPOKEN);
        quote.expected_output_tokens = None;
        quote.output_token_cap = None;
        let body = AnthropicMessagesClient::body(&quote, "claude-sonnet").unwrap();
        assert_eq!(
            body["max_tokens"],
            json!(DEFAULT_MAX_TOKENS),
            "a Messages request without max_tokens is a 400, so there is no \
             `let the model decide` to fall back to"
        );
    }

    /// **The ceiling on the wire is the client's, never the router's estimate.**
    ///
    /// M11.1's F1, on this side of the seam: `expected_output_tokens` is what
    /// the turn was *priced* at (256 by default, and nothing overrides it), and
    /// while it was also what this body sent, every answer this client
    /// dispatched was cut off at roughly a paragraph — reported to the client
    /// as an ordinary `stop_reason` and to nobody as a defect.
    ///
    /// The estimate is left set in both arms deliberately: an implementation
    /// that reads it here passes an assertion that only sets the cap, so the
    /// second arm — a large estimate that must *not* reach the wire — is the
    /// one carrying the finding.
    #[test]
    fn the_wire_ceiling_is_the_declared_cap_and_never_the_pricing_estimate() {
        let mut quote = quote(TurnCredential::Absent, SPOKEN);
        quote.expected_output_tokens = Some(256);
        quote.output_token_cap = Some(64_000);
        let body = AnthropicMessagesClient::body(&quote, "claude-sonnet").unwrap();
        assert_eq!(
            body["max_tokens"],
            json!(64_000),
            "the client asked for 64 000 tokens and the router expected 256 of \
             them; the ceiling sent upstream is the client's"
        );

        quote.output_token_cap = None;
        quote.expected_output_tokens = Some(100_000);
        let body = AnthropicMessagesClient::body(&quote, "claude-sonnet").unwrap();
        assert_eq!(
            body["max_tokens"],
            json!(DEFAULT_MAX_TOKENS),
            "with no declared cap the fallback is this client's own default — a \
             pricing estimate is not a ceiling in either direction"
        );
    }

    #[test]
    fn a_stored_key_goes_out_bare_in_x_api_key_and_never_as_a_bearer() {
        let client = AnthropicMessagesClient::new().unwrap();
        let stored = TurnCredential::Stored(Secret::api_key("sk-ant-api03-ZZZZ").unwrap());
        let route = client.route(&stored, "anthropic").unwrap();

        assert_eq!(route.headers["x-api-key"], "sk-ant-api03-ZZZZ");
        assert!(
            route.headers.get(reqwest::header::AUTHORIZATION).is_none(),
            "Anthropic authenticates on x-api-key; a bearer beside it is a 401 \
             whose message does not say why"
        );
        assert!(
            route.headers["x-api-key"].is_sensitive(),
            "the HTTP stack must not render this in its own diagnostics"
        );
        assert_eq!(route.headers["anthropic-version"], ANTHROPIC_VERSION);
        assert!(
            matches!(route.credential, TurnCredential::Stored(_)),
            "the route carries the whole credential, so the redaction path \
             cannot be reached with one it does not scrub"
        );
    }

    /// F4 (thermo-nuclear review of d0821f9, **valid**): the design names OpenRouter's
    /// GA `/messages` route as the second `anthropic_messages`-speaking
    /// provider, "stored-key only", and
    /// `route()`'s `Stored` arm used to insert `API_KEY_HEADER` unconditionally
    /// for every provider name — while OpenRouter's `/messages` route
    /// authenticates only on `Authorization: Bearer`, never `x-api-key`
    /// (probed live: `x-api-key:` + `anthropic-version:` ->
    /// `"Missing Authentication header"`). So that
    /// provider could not authenticate at all.
    ///
    /// **The remedy is configuration, not a host sniff**, which is why this
    /// test builds the client the way the composition root builds an OpenRouter
    /// definition rather than by pointing it at OpenRouter's hostname: a
    /// `route()` that branched on the base URL would mis-authenticate every
    /// gateway fronting either provider under a third name. The control below
    /// is what proves the style is doing the work.
    #[test]
    fn a_stored_key_against_openrouters_messages_route_authenticates_with_a_bearer() {
        let openrouter = AnthropicMessagesClient::with_bases(
            "https://openrouter.ai/api/v1",
            "https://openrouter.ai/api/v1",
        )
        .unwrap()
        .with_messages_path("/messages")
        .with_stored_auth_style(StoredAuthStyle::Bearer);
        let stored = TurnCredential::Stored(Secret::api_key("sk-or-v1-ZZZZ").unwrap());
        let route = openrouter.route(&stored, "openrouter").unwrap();

        assert_eq!(
            route.headers[reqwest::header::AUTHORIZATION],
            "Bearer sk-or-v1-ZZZZ",
            "OpenRouter's /messages route authenticates only on `Authorization: \
             Bearer`, and it wants the scheme prefix; a bare key there answers \
             \"Missing Authentication header\" on every attempt -- F4"
        );
        assert!(route.headers[reqwest::header::AUTHORIZATION].is_sensitive());
        // The mirror negative, for the same reason the Anthropic test asserts no
        // bearer: a client that sent the key both ways passes a `contains` and
        // still leaks the key to a provider that had no business seeing it.
        assert!(
            route.headers.get("x-api-key").is_none(),
            "{:?}",
            route.headers
        );
        // The envelope is stamped on this provider too -- OpenRouter's Messages
        // route requires the version header exactly as the first-party one does.
        assert_eq!(route.headers["anthropic-version"], ANTHROPIC_VERSION);

        // CONTROL: the same origin, the same key, no style configured. Still
        // `x-api-key`, because the *definition* decides and the default is the
        // first-party convention -- so the assertions above are about the
        // configured style and not about this client having become a bearer
        // client for everyone.
        let default_style = AnthropicMessagesClient::with_bases(
            "https://openrouter.ai/api/v1",
            "https://openrouter.ai/api/v1",
        )
        .unwrap();
        let route = default_style.route(&stored, "openrouter").unwrap();
        assert_eq!(route.headers["x-api-key"], "sk-or-v1-ZZZZ");
        assert!(route.headers.get(reqwest::header::AUTHORIZATION).is_none());
    }

    /// The spellings a catalog file may name, pinned the way `WireProtocol`'s
    /// are.
    ///
    /// The config boundary refuses anything else, and it builds its refusal by
    /// listing [`StoredAuthStyle::ALL`] — so a style added here without a
    /// spelling an operator can write would produce a refusal naming a value
    /// no file could contain.
    #[test]
    fn the_auth_styles_are_spelled_the_way_a_config_file_would_write_them() {
        assert_eq!(StoredAuthStyle::default(), StoredAuthStyle::XApiKey);
        for (style, spelling) in [
            (StoredAuthStyle::XApiKey, "x_api_key"),
            (StoredAuthStyle::Bearer, "bearer"),
        ] {
            assert_eq!(style.wire_name(), spelling);
            assert_eq!(StoredAuthStyle::from_wire_name(spelling), Some(style));
        }
        // A spelling nothing implements is `None` rather than the default: the
        // boundary turns that into a refusal naming the field, where a silent
        // fallback would send an OpenRouter key out in a header that provider
        // ignores and report it as a 401 forever.
        assert_eq!(StoredAuthStyle::from_wire_name("x-api-key"), None);
        assert_eq!(StoredAuthStyle::from_wire_name("Bearer"), None);
        assert_eq!(StoredAuthStyle::ALL.len(), 2);
    }

    #[test]
    fn a_provider_definition_moves_the_route_and_cannot_displace_the_credential() {
        let client = AnthropicMessagesClient::with_bases(
            "https://gateway.test/anthropic/",
            "https://gateway.test/anthropic/",
        )
        .unwrap()
        .with_messages_path("/messages")
        .with_extra_headers([
            ("X-Gateway-Tenant".to_string(), "roundhouse".to_string()),
            // PROBE: a definition that tries to supply its own credential and
            // its own envelope. Neither may win — the first would let a file
            // that is not the credential file decide whose money a turn spends,
            // and the second would describe a body this client did not build.
            ("x-api-key".to_string(), "sk-ant-not-ours".to_string()),
            ("anthropic-version".to_string(), "1999-01-01".to_string()),
        ])
        .unwrap();
        assert_eq!(client.messages_path, "/messages");

        let stored = TurnCredential::Stored(Secret::api_key("sk-ant-api03-REAL").unwrap());
        let route = client.route(&stored, "anthropic").unwrap();
        assert_eq!(
            route.base, "https://gateway.test/anthropic",
            "slash trimmed"
        );
        assert_eq!(route.headers["x-gateway-tenant"], "roundhouse");
        assert_eq!(route.headers["x-api-key"], "sk-ant-api03-REAL");
        assert_eq!(route.headers["anthropic-version"], ANTHROPIC_VERSION);

        // A header the HTTP stack cannot carry is a boot-time refusal rather
        // than a request that silently goes out without it.
        assert!(
            AnthropicMessagesClient::new()
                .unwrap()
                .with_extra_headers([("not a header".to_string(), "x".to_string())])
                .is_err()
        );
    }

    #[test]
    fn a_forwarded_seat_rides_the_redirect_disabled_client_with_its_headers_verbatim() {
        // The allowlist row for `anthropic` lands with the edge work in this
        // same milestone, so this exercises the client's forwarding *mechanism*
        // through the one provider that has a row today. What is being asserted
        // is this file's half: which transport, which base, and that the
        // caller's headers survive the hop unchanged.
        let client = AnthropicMessagesClient::with_bases(
            "https://api.example.test",
            "https://seat.example.test",
        )
        .unwrap();

        let bearer = "Bearer eyJhbGciOiJub25lIn0.e30.seat-token";
        let forwarded = TurnCredential::Forwarded(
            PresentedCredential::captured(|name| match name {
                "authorization" => Some(bearer.to_string()),
                _ => None,
            })
            .unwrap()
            .for_provider("openai")
            .unwrap(),
        );
        let seat = client.route(&forwarded, "openai").unwrap();

        assert_eq!(seat.base, "https://seat.example.test");
        assert_eq!(seat.headers[reqwest::header::AUTHORIZATION], bearer);
        assert!(seat.headers[reqwest::header::AUTHORIZATION].is_sensitive());
        assert_eq!(seat.headers["anthropic-version"], ANTHROPIC_VERSION);
        assert!(matches!(seat.credential, TurnCredential::Forwarded(_)));

        // The two routes are different `reqwest::Client`s, so a forwarded
        // credential never shares a connection pool with the deployment's own
        // key. Redirects are refused on *both* since F1 — a stored `x-api-key`
        // is no more strippable by `reqwest` than a seat's bearer is — so pool
        // separation is now the whole of what two clients buy, and this is the
        // assertion that says so.
        let stored = TurnCredential::Stored(Secret::api_key("sk-ant-api03-ZZZZ").unwrap());
        let byok = client.route(&stored, "anthropic").unwrap();
        assert_eq!(byok.base, "https://api.example.test");
        assert!(
            !std::ptr::eq(byok.client, seat.client),
            "a forwarded seat must not share a connection pool with a stored key"
        );
    }

    /// One labelled block. Its text depends only on its own index, which is
    /// what lets [`segments_of`] build "the same request, but with more
    /// segments appended" instead of a differently-worded one.
    fn labelled_segment(index: usize) -> String {
        format!("<|item{index}|>content for item {index} ")
    }

    /// `n` segments and the boundary list that cuts the joined text at exactly
    /// those seams.
    ///
    /// **A prompt of `n` segments is a byte-prefix of one of `n' > n`
    /// segments**, and the first `n` boundaries agree between the two, because
    /// each segment's bytes depend only on its own index and not on how many
    /// segments follow it. That is the shape a real session has across two
    /// requests to the same target: the earlier turns render identically and
    /// only the newest one is appended.
    fn segments_of(n: usize) -> (String, Vec<usize>) {
        let mut prompt = String::new();
        let mut boundaries = Vec::new();
        for index in 0..n {
            prompt.push_str(&labelled_segment(index));
            if index + 1 < n {
                boundaries.push(prompt.len());
            }
        }
        (prompt, boundaries)
    }

    /// Every block index carrying a `cache_control` marker, in block order.
    fn breakpoint_indices(body: &Value) -> Vec<usize> {
        body["messages"][0]["content"]
            .as_array()
            .expect("blocks")
            .iter()
            .enumerate()
            .filter(|(_, block)| block.get("cache_control").is_some())
            .map(|(index, _)| index)
            .collect()
    }

    /// What the next request to the same target is told about `history`'s
    /// marker, through the path a real turn takes: the placement the engine
    /// asks for before dispatch, the ledger record the session fold makes of
    /// it, and the ledger read that builds the next quote. Nothing here states
    /// the answer, so a test that feeds its result forward is testing the data
    /// flow rather than a hand-written premise.
    fn recorded_after(history: &FrontierQuote) -> PreviousMarker {
        let marker = history
            .marker_placement()
            .expect("the fixture is a quote this client can send")
            .block_marker(|_| 0);
        let mut ledger = roundhouse_core::routing::CacheLedger::new();
        let segment_count = history.segments().expect("valid segments").len() as u64;
        ledger.record(&history.target, 0, 0, segment_count, marker);
        PreviousMarker::of(ledger.state_for(&history.target).as_ref())
    }

    /// **The single-owner guard.** Whatever `marker_placement` reports is the
    /// furthest marker the body really carries, or `Unplaced` when it carries
    /// none — over short prompts, spent and partly spent tool allowances, and
    /// a long append with a reach-back marker. A second copy of the placement
    /// rule on either path fails one of these rows.
    #[test]
    fn the_reported_placement_is_the_last_marker_the_body_carries() {
        let tools = |count: usize| {
            json!(
                ["A", "B", "C", "D"][..count]
                    .iter()
                    .map(|name| marked_tool(name))
                    .collect::<Vec<_>>()
            )
        };
        for (segment_count, riding, previous) in [
            (1, 0, PreviousMarker::Unmarked),
            (6, 0, PreviousMarker::Unmarked),
            (6, 3, PreviousMarker::Unmarked),
            (6, 4, PreviousMarker::Unmarked),
            (31, 0, PreviousMarker::Block(4)),
            (31, 2, PreviousMarker::Block(4)),
            (31, 3, PreviousMarker::Inferred { segment_count: 6 }),
        ] {
            let (prompt, segment_boundaries) = segments_of(segment_count);
            let quote = FrontierQuote {
                prompt,
                segment_boundaries,
                previous_marker: previous,
                ..declaring(SPOKEN, tools(riding), None)
            };
            let body = AnthropicMessagesClient::body(&quote, "claude-sonnet").unwrap();
            let expected = match breakpoint_indices(&body).last() {
                Some(index) => MarkerPlacement::Block(*index),
                None => MarkerPlacement::Unplaced,
            };
            assert_eq!(
                quote.marker_placement().unwrap(),
                expected,
                "{segment_count} segments, {riding} riding, previous {previous:?}"
            );
        }
    }

    /// **CONTROL.** A dialect that caches without markers reports nothing to
    /// record, so the ledger keeps its whole-prompt prediction for it.
    #[test]
    fn a_dialect_that_caches_on_its_own_reports_no_placement() {
        let (prompt, segment_boundaries) = segments_of(6);
        let quote = FrontierQuote {
            prompt,
            segment_boundaries,
            ..quote(TurnCredential::Absent, WireProtocol::OpenAiResponses)
        };
        assert_eq!(
            quote.marker_placement().unwrap(),
            MarkerPlacement::Automatic
        );
        assert_eq!(MarkerPlacement::Automatic.block_marker(|_| 1), None);
    }

    /// The end-to-end C2 guard for the lookback marker `cache_markers::plan`
    /// places back at the previous request's recorded marker. Anthropic's cache lookup checks
    /// at most twenty block positions back from a breakpoint, counting the
    /// breakpoint itself
    /// (platform.claude.com/docs/en/build-with-claude/prompt-caching), so a
    /// client that placed only the penultimate breakpoint would lose a
    /// twenty-or-more-segment append's previous write even though the prefix
    /// bytes it covers are still byte-identical. This pins that `body()` also
    /// places the reach-back marker, so that write stays inside the window.
    #[test]
    fn a_long_append_keeps_the_previous_cache_write_inside_a_lookback_window() {
        let (prompt1, boundaries1) = segments_of(6);
        let quote1 = FrontierQuote {
            prompt: prompt1.clone(),
            segment_boundaries: boundaries1,
            ..quote(TurnCredential::Absent, SPOKEN)
        };
        let body1 = AnthropicMessagesClient::body(&quote1, "claude-sonnet").unwrap();
        let p1 = breakpoint_indices(&body1)
            .first()
            .copied()
            .expect("six segments have a stable prefix to mark");

        // Twenty items later on the same target -- the smallest append the
        // provider's window misses, so an off-by-one in the production constant
        // turns this red. The first six segments
        // are the same bytes at the same offsets, which is the premise the
        // assertion below rests on -- checked explicitly rather than merely
        // assumed from `segments_of`'s doc comment.
        let (prompt2, boundaries2) = segments_of(6 + 20);
        assert!(
            prompt2.starts_with(&prompt1),
            "the fixture's whole premise: the first six segments must be \
             byte-identical between requests, or a real prefix cache could \
             never have matched them either"
        );
        let quote2 = FrontierQuote {
            prompt: prompt2,
            segment_boundaries: boundaries2,
            // The data flow under test: the ledger records where the previous
            // dispatch to this target marked (block `p1`), and the request
            // built from that record has to reach it.
            previous_marker: recorded_after(&quote1),
            ..quote(TurnCredential::Absent, SPOKEN)
        };
        let body2 = AnthropicMessagesClient::body(&quote2, "claude-sonnet").unwrap();
        let marked = breakpoint_indices(&body2);
        assert!(
            !marked.is_empty(),
            "twenty-six segments still have a stable prefix"
        );

        // The previous write at block `p1` is reachable only from a breakpoint
        // in `p1..=p1+19` -- Anthropic's documented twenty-block lookback,
        // counting the breakpoint itself. Every marker is checked, not just the
        // first: "some marker reaches it" is the claim, and reading only one of
        // two would pass or fail on marker order rather than on reachability.
        //
        // A literal and not `CACHE_LOOKBACK_BLOCKS`: this is the provider's
        // number, stated independently, so that a wrong production constant
        // fails here instead of widening the window it is checked against.
        assert!(
            marked.iter().any(|q| *q >= p1 && *q - p1 <= 19),
            "a twenty-segment append left every breakpoint of the second \
             request at {marked:?}, none of them inside the documented \
             twenty-block lookback from the previous write at block {p1} -- so \
             the turn reads nothing from cache although the first six blocks \
             are byte-identical"
        );
    }

    /// A two-segment judge quote marks the system prefix and leaves the brief unmarked.
    #[test]
    fn a_side_calls_two_segment_quote_marks_its_stable_prefix() {
        const PREFIX: &str = "a system prompt\n\n";
        let quote = FrontierQuote {
            prompt: format!("{PREFIX}a brief"),
            segment_boundaries: vec![PREFIX.len()],
            previous_marker: PreviousMarker::Unmarked,
            ..quote(TurnCredential::Absent, SPOKEN)
        };

        let body = AnthropicMessagesClient::body(&quote, "claude-sonnet").unwrap();
        assert_eq!(
            breakpoint_indices(&body),
            vec![0],
            "the stable half is block zero and the brief is block one"
        );
        assert_eq!(
            body["messages"][0]["content"][0]["text"],
            json!(PREFIX),
            "and the marked block is the prefix itself, separator included"
        );
    }

    /// Every marker's `ttl`, in block order. `None` is the field omitted.
    fn marker_ttls(body: &Value) -> Vec<Option<String>> {
        body["messages"][0]["content"]
            .as_array()
            .expect("the request carries content blocks")
            .iter()
            .filter_map(|block| block.get("cache_control"))
            .map(|control| {
                control
                    .get("ttl")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .collect()
    }

    /// Every tool index carrying a `cache_control` marker, in tools order.
    ///
    /// The count and the positions are the client's own declaration, and
    /// normalizing a lifetime must move neither: a marker that appeared, moved
    /// or vanished would change which stretch of the request is cached and how
    /// many of the four slots are spent.
    fn tool_marker_indices(body: &Value) -> Vec<usize> {
        body.get("tools")
            .and_then(Value::as_array)
            .map(|tools| {
                tools
                    .iter()
                    .enumerate()
                    .filter(|(_, tool)| tool.get("cache_control").is_some())
                    .map(|(index, _)| index)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Every marker's `ttl` on the forwarded tools, in tools order — mirrors
    /// [`marker_ttls`] for the other array a breakpoint can land in.
    fn tool_marker_ttls(body: &Value) -> Vec<Option<String>> {
        body.get("tools")
            .and_then(Value::as_array)
            .map(|tools| {
                tools
                    .iter()
                    .filter_map(|tool| tool.get("cache_control"))
                    .map(|control| {
                        control
                            .get("ttl")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// A marker's cache lifetime in seconds; the field omitted is Anthropic's
    /// five-minute default, not zero.
    fn ttl_seconds(ttl: &Option<String>) -> u32 {
        match ttl.as_deref() {
            Some("1h") => 3_600,
            _ => 300,
        }
    }

    /// A quote long enough that both breakpoints are placed, at `lifetime`.
    ///
    /// `PreviousMarker::Block(4)` names a previous dispatch recorded as
    /// marking block 4, a gap of 25 blocks from this quote's own 29 and past
    /// `CACHE_LOOKBACK_BLOCKS` (20), which is why `plan` places a marker at
    /// both blocks: block 4 is far enough back that Anthropic's own cache
    /// lookup would not reach it unasked.
    fn quote_at_ttl(lifetime: CacheLifetime) -> FrontierQuote {
        let (prompt, boundaries) = segments_of(6 + 25);
        FrontierQuote {
            prompt,
            segment_boundaries: boundaries,
            previous_marker: PreviousMarker::Block(4),
            cache_lifetime: lifetime,
            ..quote(TurnCredential::Absent, SPOKEN)
        }
    }

    /// A target whose catalog entry declares an hour asks for an hour on both
    /// markers — one lifetime per entry, or the router would price warmth a
    /// shorter marker already let expire.
    #[test]
    fn a_one_hour_cache_model_requests_the_one_hour_ttl() {
        let body =
            AnthropicMessagesClient::body(&quote_at_ttl(CacheLifetime::OneHour), "claude-sonnet")
                .unwrap();

        let ttls = marker_ttls(&body);
        assert_eq!(
            ttls.len(),
            2,
            "the fixture must place both markers, or this asserts nothing about \
             the second one: {ttls:?}"
        );
        assert!(
            ttls.iter().all(|ttl| ttl.as_deref() == Some("1h")),
            "every marker on a one-hour target carries the hour: {ttls:?}"
        );
    }

    /// **CONTROL.** Five minutes is the field *omitted*, never `"5m"` — the
    /// default a request gets, whether a target's catalog entry names it
    /// explicitly or declares no lifetime at all. The two are one value,
    /// [`CacheLifetime::Default`]: a marker with no `ttl` field is the wire's
    /// own answer to both.
    #[test]
    fn a_five_minute_cache_model_keeps_the_default_marker() {
        let body =
            AnthropicMessagesClient::body(&quote_at_ttl(CacheLifetime::Default), "claude-sonnet")
                .unwrap();

        let ttls = marker_ttls(&body);
        assert_eq!(ttls.len(), 2, "the fixture must place both markers");
        assert!(
            ttls.iter().all(Option::is_none),
            "a five-minute target names no ttl at all: {ttls:?}"
        );
    }

    /// **Ties `CacheLifetime` to the pinned wire vocabulary.** A third TTL
    /// this dialect ever grew would land in `wire::SPEC_CACHE_CONTROL_TTLS`
    /// first (the spec-pin test in `wire.rs` sees to that) and would have to
    /// gain a `CacheLifetime` variant before anything could route on it --
    /// this is the test that goes red the day those two sets disagree.
    #[test]
    fn every_cache_lifetime_speaks_a_spelling_the_spec_pins() {
        use std::collections::HashSet;
        // `Default`'s spelling is the field *omitted*, which is exactly what
        // `wire::CACHE_TTL_5M` documents that omission as meaning -- so it is
        // named here rather than read off `CacheLifetime::wire`, which
        // answers `None` for it on purpose.
        let ours: HashSet<&str> = [wire::CACHE_TTL_5M, CacheLifetime::OneHour.wire().unwrap()]
            .into_iter()
            .collect();
        let spec: HashSet<&str> = wire::SPEC_CACHE_CONTROL_TTLS.into_iter().collect();
        assert_eq!(
            ours, spec,
            "a lifetime this wire offers with no CacheLifetime variant would be silently \
             unreachable; one this type claims that the wire does not offer would be \
             refused by every catalog entry that names it"
        );
    }

    /// A side call to an hour-long target asks for the hour on the one marker
    /// it places -- the lifetime is the target's, not the call's kind.
    #[test]
    fn a_side_calls_marker_carries_its_targets_lifetime() {
        const PREFIX: &str = "a system prompt\n\n";
        for (lifetime, expected) in [
            (CacheLifetime::OneHour, vec![Some("1h".to_string())]),
            // The five-minute default is the field omitted, never `"5m"`.
            (CacheLifetime::Default, vec![None]),
        ] {
            let quote = FrontierQuote {
                prompt: format!("{PREFIX}a brief"),
                segment_boundaries: vec![PREFIX.len()],
                cache_lifetime: lifetime,
                ..quote(TurnCredential::Absent, SPOKEN)
            };
            let body = AnthropicMessagesClient::body(&quote, "claude-sonnet").unwrap();
            assert_eq!(marker_ttls(&body), expected, "{lifetime:?}");
        }
    }

    /// Anthropic requires every `1h` marker to precede every shorter one, and
    /// `tools` serializes ahead of `messages` — so a one-hour target that
    /// upgrades this client's own block markers while forwarding the client's
    /// default-ttl tool marker untouched emits the order the API forbids.
    ///
    /// Roundhouse owns the markers in the requests it builds, so the forwarded
    /// marker adopts the target's lifetime rather than the turn being refused.
    /// The lifetime is *all* that moves: the definition, its schema, and the
    /// marker's position are the client's declaration and stay its own.
    #[test]
    fn an_hour_long_target_lifts_a_shorter_tool_marker_to_the_hour() {
        let tool = json!({
            "name": "A",
            "description": "search",
            "input_schema": { "type": "object", "properties": { "q": { "type": "string" } } },
            // Omitted ttl: a real client's default marker, never spelled "5m".
            "cache_control": { "type": "ephemeral" },
        });
        let quote = FrontierQuote {
            tools: Some(json!([tool])),
            tools_dialect: Some(SPOKEN),
            ..quote_at_ttl(CacheLifetime::OneHour)
        };

        let body = AnthropicMessagesClient::body(&quote, "claude-sonnet")
            .expect("a marker roundhouse can normalize is never a refusal");

        let tool_ttls = tool_marker_ttls(&body);
        let block_ttls = marker_ttls(&body);
        assert!(
            !tool_ttls.is_empty() && !block_ttls.is_empty(),
            "the fixture must place both a tool marker and a block marker, or \
             this asserts nothing about their relative order: tools={tool_ttls:?} \
             blocks={block_ttls:?}"
        );
        assert!(
            tool_ttls
                .iter()
                .chain(block_ttls.iter())
                .all(|ttl| ttl.as_deref() == Some(wire::CACHE_TTL_1H)),
            "one lifetime per request, the forwarded markers included: \
             tools={tool_ttls:?} blocks={block_ttls:?}"
        );

        let seconds: Vec<u32> = tool_ttls
            .iter()
            .chain(block_ttls.iter())
            .map(ttl_seconds)
            .collect();
        assert!(
            seconds.windows(2).all(|pair| pair[0] >= pair[1]),
            "provider order is tools then message content, and Anthropic \
             requires ttl to never increase across that sequence: tools={tool_ttls:?} \
             blocks={block_ttls:?} (seconds {seconds:?})"
        );

        assert_eq!(
            tool_marker_indices(&body),
            vec![0],
            "normalizing a lifetime neither adds a marker nor moves one"
        );
        assert_eq!(
            body["tools"],
            json!([{
                "name": "A",
                "description": "search",
                "input_schema": { "type": "object", "properties": { "q": { "type": "string" } } },
                "cache_control": { "type": "ephemeral", "ttl": "1h" },
            }]),
            "the ttl is the only field of the client's toolbox that moved"
        );
    }

    /// The other direction: an hour the client asked for comes *down* to a
    /// five-minute target's default — the field omitted, same as this
    /// client's own block markers, and not the string `5m`.
    ///
    /// Not an ordering question — `tools` serialize first, so an hour ahead of
    /// five minutes is already the order the API wants. It is a pricing one. The
    /// catalog boundary holds a one-hour entry to the hour's write rate, twice
    /// the input rate, precisely because a five-minute entry records 1.25 times;
    /// a request that writes an hour-long entry against a five-minute entry is
    /// billed at a rate the ledger never charges and the router never quoted.
    /// The request asks for the lifetime its own price came from.
    #[test]
    fn a_five_minute_target_brings_an_hour_long_tool_marker_down_to_the_default() {
        let quote = FrontierQuote {
            tools: Some(json!([{
                "name": "A",
                "input_schema": { "type": "object" },
                "cache_control": { "type": "ephemeral", "ttl": "1h" },
            }])),
            tools_dialect: Some(SPOKEN),
            ..quote_at_ttl(CacheLifetime::Default)
        };

        let body = AnthropicMessagesClient::body(&quote, "claude-sonnet").unwrap();

        assert_eq!(tool_marker_indices(&body), vec![0]);
        assert_eq!(
            tool_marker_ttls(&body),
            vec![None],
            "five minutes is the field omitted, never the string `5m`"
        );
        assert_eq!(
            body["tools"][0]["cache_control"],
            json!({ "type": "ephemeral" }),
            "the marker keeps its type and loses only the lifetime"
        );
        assert!(
            marker_ttls(&body).iter().all(Option::is_none),
            "and the blocks this client originates carry the same default"
        );
    }

    /// **The slot-accounting guard.** Normalizing a lifetime changes no marker
    /// count, so the allowance arithmetic decides exactly what it decided
    /// before.
    ///
    /// Three riding markers is the discriminating case: one slot free, which the
    /// penultimate block takes and the lookback marker does not. A normalizer
    /// that added, dropped or doubled a marker would move this to `[4, 29]` or
    /// to `[]` while the lifetimes still looked right.
    #[test]
    fn normalizing_three_riding_markers_leaves_the_block_allowance_unchanged() {
        let quote = FrontierQuote {
            tools: Some(json!([
                marked_tool("A"),
                marked_tool("B"),
                marked_tool("C")
            ])),
            tools_dialect: Some(SPOKEN),
            ..quote_at_ttl(CacheLifetime::OneHour)
        };

        let body = AnthropicMessagesClient::body(&quote, "claude-sonnet").unwrap();

        assert_eq!(
            tool_marker_ttls(&body),
            vec![
                Some(wire::CACHE_TTL_1H.to_string()),
                Some(wire::CACHE_TTL_1H.to_string()),
                Some(wire::CACHE_TTL_1H.to_string())
            ],
            "every forwarded marker adopts the target's hour"
        );
        assert_eq!(tool_marker_indices(&body), vec![0, 1, 2]);
        assert_eq!(
            breakpoint_indices(&body),
            vec![29],
            "three riding markers still leave exactly one slot, and the \
             penultimate block still takes it"
        );
    }

    /// The same at the saturated boundary: four riding markers spend the
    /// allowance whatever lifetime they carry, and this client still sends none
    /// of its own.
    #[test]
    fn normalizing_four_riding_markers_still_spends_the_whole_allowance() {
        let quote = FrontierQuote {
            tools: Some(json!([
                marked_tool("A"),
                marked_tool("B"),
                marked_tool("C"),
                marked_tool("D")
            ])),
            tools_dialect: Some(SPOKEN),
            ..quote_at_ttl(CacheLifetime::OneHour)
        };

        let body = AnthropicMessagesClient::body(&quote, "claude-sonnet").unwrap();

        assert_eq!(tool_marker_indices(&body), vec![0, 1, 2, 3]);
        assert!(
            tool_marker_ttls(&body)
                .iter()
                .all(|ttl| ttl.as_deref() == Some(wire::CACHE_TTL_1H)),
            "{:?}",
            tool_marker_ttls(&body)
        );
        assert_eq!(
            breakpoint_indices(&body),
            Vec::<usize>::new(),
            "the allowance is spent; a fifth marker is a 400 whatever its \
             lifetime"
        );
    }

    /// **CONTROL.** A property a client happened to name `cache_control` inside
    /// a tool's own argument schema is not a breakpoint, and normalization does
    /// not descend into one.
    ///
    /// The same reasoning as [`cache_markers::breakpoints_in`]: only the array's
    /// top level is where the wire puts a marker. Rewriting a `ttl` inside `input_schema`
    /// would change what the client's tool accepts — a toolbox edit, which is
    /// the one thing forwarding exists to avoid.
    #[test]
    fn a_schema_property_named_cache_control_is_neither_counted_nor_rewritten() {
        let schema = json!({
            "type": "object",
            "properties": {
                "cache_control": { "type": "object", "ttl": "1h" },
            },
        });
        let quote = FrontierQuote {
            tools: Some(json!([{
                "name": "A",
                "input_schema": schema.clone(),
            }])),
            tools_dialect: Some(SPOKEN),
            ..quote_at_ttl(CacheLifetime::OneHour)
        };

        let body = AnthropicMessagesClient::body(&quote, "claude-sonnet").unwrap();

        assert_eq!(
            body["tools"][0]["input_schema"], schema,
            "a schema is the tool's own argument vocabulary, never a marker"
        );
        assert_eq!(
            tool_marker_indices(&body),
            Vec::<usize>::new(),
            "and it spends none of the request's four slots"
        );
        assert_eq!(
            breakpoint_indices(&body),
            vec![4, 29],
            "so both of this client's own markers are still placed"
        );
    }

    /// **CONTROL (fleet-redis-3), live.** Riding zero tool markers, a
    /// six-segment dispatch marks its own penultimate block (index 4), and
    /// that placement is what the ledger records for the *next* request, so
    /// the following long-append quote correctly reaches back for it.
    #[test]
    fn a_history_with_no_riding_markers_marks_its_own_penultimate_block() {
        let (prompt, boundaries) = segments_of(6);
        let history = FrontierQuote {
            prompt,
            segment_boundaries: boundaries,
            ..quote(TurnCredential::Absent, SPOKEN)
        };
        let body = AnthropicMessagesClient::body(&history, "claude-sonnet").unwrap();
        assert_eq!(
            breakpoint_indices(&body),
            vec![4],
            "six segments, no riding markers: the penultimate block is marked"
        );

        let (prompt, boundaries) = segments_of(6 + 25);
        let following = FrontierQuote {
            prompt,
            segment_boundaries: boundaries,
            previous_marker: recorded_after(&history),
            ..quote(TurnCredential::Absent, SPOKEN)
        };
        let body = AnthropicMessagesClient::body(&following, "claude-sonnet").unwrap();
        assert_eq!(
            breakpoint_indices(&body),
            vec![4, 29],
            "the reach-back marker at 4 is correct: the history above wrote it"
        );
    }

    /// **fleet-redis-3, CORRECTNESS.** Riding four tool markers, the *same*
    /// six-segment dispatch places no block marker at all -- the allowance is
    /// already spent (the four-marker case
    /// `normalizing_four_riding_markers_still_spends_the_whole_allowance`
    /// pins above). Its item count is the control's, so a ledger that kept
    /// only the count told the next request to reach back for block 4 exactly
    /// as it does for the control, and the following quote spent a slot and a
    /// write premium on a marker that could read nothing. The ledger now records that no marker was
    /// placed, and the following quote takes its input from that record.
    #[test]
    fn a_history_with_four_riding_markers_places_no_block_marker_the_next_quote_can_reach_back_for()
    {
        let (prompt, boundaries) = segments_of(6);
        let history = FrontierQuote {
            prompt,
            segment_boundaries: boundaries,
            ..declaring(
                SPOKEN,
                json!([
                    marked_tool("A"),
                    marked_tool("B"),
                    marked_tool("C"),
                    marked_tool("D")
                ]),
                None,
            )
        };
        let body = AnthropicMessagesClient::body(&history, "claude-sonnet").unwrap();
        assert_eq!(
            breakpoint_indices(&body),
            Vec::<usize>::new(),
            "four riding markers already spent the allowance: nothing is written at block 4"
        );

        // The control's following quote, but built from what the ledger
        // recorded about *this* history.
        let (prompt, boundaries) = segments_of(6 + 25);
        let following = FrontierQuote {
            prompt,
            segment_boundaries: boundaries,
            previous_marker: recorded_after(&history),
            ..quote(TurnCredential::Absent, SPOKEN)
        };
        let body = AnthropicMessagesClient::body(&following, "claude-sonnet").unwrap();
        assert_eq!(
            breakpoint_indices(&body),
            vec![29],
            "block 4 was never written by the history above; the following quote \
             must not reach back for a cache entry that does not exist"
        );
    }

    #[test]
    fn thinking_disabled_list_matches_exact_comma_separated_model_ids() {
        assert!(AnthropicMessagesClient::thinking_disabled_in(
            "hy4-flash",
            "hy4-flash"
        ));
        assert!(AnthropicMessagesClient::thinking_disabled_in(
            "hy4-flash",
            "other, hy4-flash ,another"
        ));
        assert!(!AnthropicMessagesClient::thinking_disabled_in(
            "hy4",
            "hy4-flash"
        ));
        assert!(!AnthropicMessagesClient::thinking_disabled_in(
            "hy4-flash",
            ""
        ));
    }
}

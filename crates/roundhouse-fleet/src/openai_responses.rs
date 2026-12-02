// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The first real provider client: OpenAI Responses, over two auth modes.
//!
//! One client, two routes, and the route is chosen by the credential the quote
//! carries rather than by configuration — because the credential is the only
//! thing that knows. Stage 0's auth ruling establishes that the same choice is
//! made on the client's side by `requires_openai_auth`, and that setting it
//! wrongly fails *silently* in both directions; this file is the server half of
//! that pair, and it is written so that every way of getting it wrong is loud.
//!
//! - **[`TurnCredential::Stored`]** — BYOK. `Authorization: Bearer <key>` from
//!   the resolved secret, against the platform API (or whatever base URL the
//!   deployment configured). Roundhouse authenticates as itself.
//! - **[`TurnCredential::Forwarded`]** — pass-through. The caller's own
//!   `Authorization` and `ChatGPT-Account-ID` go upstream verbatim, against the
//!   endpoint a device login implies. Roundhouse authenticates as nobody; it
//!   carries somebody else's proof and never holds one of its own.
//! - **[`TurnCredential::Absent`]** — refused, before a socket is opened. An
//!   unauthenticated request to a frontier endpoint is precisely the failure
//!   the auth ruling found on the client side, where codex sends one and
//!   reports nothing.
//!
//! Four properties are Switchyard's design, cited rather than depended on
//! (`/workspace/nvidia/switchyard` @ `5341f71`):
//!
//! 1. **A separate, redirect-disabled client carries forwarded credentials**
//!    (`crates/libsy-llm-client/src/client.rs:115-118, 299-303`). A 3xx from
//!    the configured host to any other origin would otherwise re-present the
//!    user's bearer there, and `reqwest`'s default policy follows up to ten of
//!    them. The stored-key route keeps the ordinary client: roundhouse's own
//!    key following a redirect is a smaller problem than a user's session
//!    token doing so, and refusing redirects outright on that path would break
//!    deployments behind an ordinary rewriting proxy.
//! 2. **Forwarded headers come from an explicit per-provider allowlist**
//!    (`backend.rs:179-211`), enforced here by construction: the client can
//!    only ask a
//!    [`ForwardedCredential`](roundhouse_core::control::ForwardedCredential) for
//!    its headers, and the only way to build one is through the allowlist — see
//!    [`roundhouse_core::control::PresentedCredential::for_provider`].
//! 3. **An upstream's error body is redacted of any echoed credential**
//!    (`backend.rs:214-240`) before it is returned, logged, or becomes an event
//!    payload. A provider that rejects a bearer commonly quotes it back — and
//!    it quotes a stored API key back just as readily, which is why the
//!    redaction is asked of [`TurnCredential`] rather than of the forwarded
//!    half: a `Route` carries the whole credential, so there is no arm the
//!    scrub can be reached without.
//! 4. **Forwarding is mutually exclusive with a stored key** (`config.rs:873-877`).
//!    Here that is a property of the type — [`TurnCredential`] has one arm, not
//!    a pair of optional fields — decided at the control plane, not here.
//!
//! **What is never logged.** No line in this file renders a credential.
//! `Secret` and the forwarded credential both redact in `Debug`, which covers
//! the accidental `?` on a quote; what the two seams named `reveal` and `headers`
//! return is put on a request and nowhere else. Every upstream error body goes
//! through [`TurnCredential::redact`] first — every arm of it, the stored key
//! as well as the forwarded seat.

mod stream;

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::BoxStream;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde_json::{Value, json};

use roundhouse_core::control::TurnCredential;
use roundhouse_core::routing::Target;

use crate::frontier::{FrontierClient, FrontierError, FrontierQuote, FrontierStream};
use crate::usage::WireProtocol;
use stream::SseDecoder;

/// Where a stored key authenticates: the platform API.
pub const DEFAULT_API_BASE: &str = "https://api.openai.com/v1";

/// Where a forwarded ChatGPT device login authenticates.
///
/// Read from codex `3b45c29`: a `CodexAuth` in ChatGPT mode is
/// wrapped into a bearer and sent to the provider's configured `base_url`, and
/// `https://chatgpt.com/backend-api/codex` is what that defaults to
/// (`model-provider-info/src/lib.rs:39, 289-303`). It is a *different* origin
/// from the platform API and takes a different credential, which is why the two
/// bases are separate fields rather than one with a header switch.
pub const DEFAULT_PASS_THROUGH_BASE: &str = "https://chatgpt.com/backend-api/codex";

/// Where the Responses route lives under a base URL, absent a definition
/// saying otherwise.
///
/// OpenAI serves it here and so does OpenRouter
/// (`https://openrouter.ai/api/v1/responses`, GA since 2026-07-25). A
/// deployment addressing something else — a Dynamo frontend behind a path
/// prefix, a `switchyard-server` — states its own path in the catalog's
/// `providers` section rather than editing this constant, which is the whole
/// point of routes being data.
pub const DEFAULT_RESPONSES_PATH: &str = "/responses";

/// The dialect this client serializes. Anything else is refused rather than
/// mis-serialized — see [`FrontierError::UnsupportedDialect`].
const SPOKEN: WireProtocol = WireProtocol::OpenAiResponses;

/// Executes turns against an OpenAI-Responses upstream.
///
/// Holds two `reqwest::Client`s rather than one, and the reason is property (1)
/// above: connection pools are per client, so this is also what keeps forwarded
/// traffic and roundhouse's own traffic on separate pools — a user's bearer and
/// the deployment's key never share a connection.
pub struct OpenAiResponsesClient {
    /// For stored keys. Ordinary redirect policy.
    direct: reqwest::Client,
    /// For forwarded credentials. Redirects disabled, so a credential cannot
    /// follow one to another origin.
    forwarding: reqwest::Client,
    api_base: String,
    pass_through_base: String,
    /// The path under the base URL that a Responses request is POSTed to.
    ///
    /// Configurable since M10.1's provider registry, because the same client
    /// now serves several origins and they do not all agree on where the route
    /// lives — the whole content of a `providers` entry's
    /// `routes.responses`. [`DEFAULT_RESPONSES_PATH`] is what a definition that
    /// says nothing gets, which is what OpenAI and OpenRouter both use.
    responses_path: String,
    /// Static headers this provider asked for, sent on every request.
    ///
    /// Applied *before* the credential headers and never after — see
    /// [`Self::route`]. A definition that could overwrite `Authorization`
    /// would be a file that is not the credential file deciding whose money a
    /// turn spends.
    extra_headers: HeaderMap,
}

impl OpenAiResponsesClient {
    /// A client against the published endpoints.
    ///
    /// Fallible because building a `reqwest::Client` is: a process with no
    /// usable TLS backend cannot serve frontier turns, and discovering that at
    /// the first dispatch rather than at composition would fail one tenant's
    /// turn instead of failing to start.
    pub fn new() -> Result<Self, FrontierError> {
        Self::with_bases(DEFAULT_API_BASE, DEFAULT_PASS_THROUGH_BASE)
    }

    /// The same client against named base URLs.
    ///
    /// Two of them, because the two auth modes genuinely address different
    /// origins. A test points both at one mock upstream; a deployment behind a
    /// corporate egress proxy points both at it.
    pub fn with_bases(
        api_base: impl Into<String>,
        pass_through_base: impl Into<String>,
    ) -> Result<Self, FrontierError> {
        let build = |builder: reqwest::ClientBuilder| {
            builder.build().map_err(|source| {
                FrontierError::Upstream(format!("could not build an HTTP client: {source}"))
            })
        };
        Ok(Self {
            direct: build(reqwest::Client::builder())?,
            // Switchyard's `forward_auth_client`, and the comment there is the
            // whole argument: "A redirect could move provider-specific headers
            // to another origin. Forwarded credentials are sent only to the
            // configured URL." (`client.rs:115-118` @ `5341f71`.)
            forwarding: build(
                reqwest::Client::builder().redirect(reqwest::redirect::Policy::none()),
            )?,
            api_base: trim_base(api_base.into()),
            pass_through_base: trim_base(pass_through_base.into()),
            responses_path: DEFAULT_RESPONSES_PATH.to_string(),
            extra_headers: HeaderMap::new(),
        })
    }

    /// Serve the Responses route at a path other than
    /// [`DEFAULT_RESPONSES_PATH`].
    ///
    /// A builder rather than a fifth constructor argument: every existing call
    /// site means the default, and a parameter they all had to spell would put
    /// the same string in a dozen places for one deployment that needs a
    /// different one.
    pub fn with_responses_path(mut self, path: impl Into<String>) -> Self {
        self.responses_path = path.into();
        self
    }

    /// Send `headers` on every request this client makes.
    ///
    /// Fallible because a header name or value that the HTTP stack will not
    /// accept is a configuration mistake, and discovering it at the first
    /// dispatch would fail one tenant's turn for a line in a file — the same
    /// argument [`Self::new`] makes for being fallible at all. The composition
    /// root turns this into a boot refusal.
    ///
    /// Values are **not** marked sensitive: these are identification headers a
    /// gateway asks for, written in a file that is not the credential file, and
    /// marking them would hide from diagnostics exactly the fields an operator
    /// put there to be seen. A key does not belong here — it travels on the
    /// quote.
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
    /// and so the mandatory step is visible in one place:
    /// [`WireProtocol::enforce_usage_reporting`] runs on every body this client
    /// builds. It adds nothing on this dialect — Responses reports usage
    /// unconditionally — and it is wired anyway, because the obligation belongs
    /// to the client rather than to the dialect that currently happens to need
    /// no help. A client that skipped it would be correct today and silently
    /// unaccounted the day its catalog entry moved to Chat Completions.
    ///
    /// **Fallible since M11.2a's F1**, and only for one reason: a toolbox
    /// declared on another dialect that cannot be honestly restated in this one
    /// is refused here, before a socket, rather than posted and 400'd. Nothing
    /// else in this function can fail.
    fn body(quote: &FrontierQuote, model: &str) -> Result<Value, FrontierError> {
        // Resolved first, because it can refuse -- see
        // [`FrontierQuote::tools_for`].
        let (tools, tool_choice) = quote.tools_for(SPOKEN)?;
        let mut body = json!({
            "model": model,
            "stream": true,
            "input": [{
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": quote.prompt }],
            }],
            // The whole point of the routing: providers use it to steer a
            // request to the node holding this session's prefix.
            "prompt_cache_key": quote.prompt_cache_key,
            // The client's declared ceiling when it named one, and otherwise
            // the router's estimate — which is the semantics this client
            // shipped with and keeps deliberately. Unlike the Messages schema,
            // `max_output_tokens` is optional here, so "let the model decide"
            // would also have been expressible; it is not chosen, because a
            // Responses turn with no ceiling at all can outrun the deadline
            // this deployment prices and reserves against. The order matters
            // and only the order: a declared cap outranks an estimate, never
            // the other way round (M11.1, F1).
            "max_output_tokens": quote.output_token_cap.or(quote.expected_output_tokens),
            // Roundhouse rebuilds every prompt from its own log, so server-side
            // conversation state would be a second history able to disagree
            // with the one the fold replays. Off, explicitly.
            "store": false,
        });
        // **The client's own tool definitions, verbatim.** Same ruling as the
        // Messages client's: the quote is transport, the client's bytes are the
        // client's, and a typed re-encoding here would be a third projection
        // that drops whatever it does not model — an `input_schema` shape this
        // build has never seen, a server-tool `type`, a freeform tool — and
        // leaves the model told about a smaller toolbox than the client has.
        //
        // Absent means no key rather than `null`. The Responses request schema
        // is not closed the way the Messages one is, so a stray `null` would not
        // 400 here; it is still not sent, because "the caller declared no tools"
        // and "the caller declared no tools *very explicitly*" are the same
        // fact, and one spelling is enough.
        //
        // **"Verbatim" is a property of the pairing rather than of these two
        // lines**, since M11.2a's F1: `tools_for` above hands back the client's
        // own bytes when the declaring surface spoke this dialect, a faithful
        // restatement of the plain function-tool core when it did not, and a
        // refusal for anything it cannot restate.
        if let Some(tools) = tools {
            body["tools"] = tools;
        }
        if let Some(tool_choice) = tool_choice {
            body["tool_choice"] = tool_choice;
        }
        quote.wire_protocol.enforce_usage_reporting(&mut body);
        Ok(body)
    }

    /// The headers, the base URL and the HTTP client this credential implies.
    ///
    /// One function, because the three answers must not be reachable
    /// separately: a caller that picked the pass-through base and the ordinary
    /// client would forward a user's bearer over a redirect-following
    /// connection, and nothing would say so.
    fn route<'a>(
        &'a self,
        credential: &'a TurnCredential,
        provider: &str,
    ) -> Result<Route<'a>, FrontierError> {
        match credential {
            TurnCredential::Stored(_) => {
                // Through `require_api_key` rather than by matching the secret
                // out: that is the one seam that yields plaintext, and routing
                // every read through it is what makes a grep for it complete.
                let key = credential.require_api_key(provider)?;
                // Seeded with the provider's static headers, then the
                // credential on top: a definition cannot displace the one
                // header that decides whose money this turn spends.
                let mut headers = self.extra_headers.clone();
                headers.insert(
                    reqwest::header::AUTHORIZATION,
                    sensitive(&format!("Bearer {key}")).ok_or_else(|| {
                        FrontierError::Upstream(
                            "the resolved key cannot be put in a header value".to_string(),
                        )
                    })?,
                );
                Ok(Route {
                    client: &self.direct,
                    base: &self.api_base,
                    headers,
                    credential,
                })
            }
            TurnCredential::Forwarded(forwarded) => {
                let mut headers = self.extra_headers.clone();
                for (name, value) in forwarded.headers() {
                    // Both halves are already bounded: the name comes from the
                    // allowlist and the value passed the edge's forwardable
                    // check. A failure here is therefore a bug rather than
                    // hostile input, and dropping the header silently would
                    // turn it into an anonymous upstream request -- so it is
                    // refused instead.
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
                    headers,
                    credential,
                })
            }
            // The loud refusal, spelled once in `require_api_key` so this
            // client and every other one say the same thing.
            TurnCredential::Absent => Err(credential
                .require_api_key(provider)
                .expect_err("Absent never yields a key")
                .into()),
        }
    }
}

/// Everything one auth mode decides, resolved together.
struct Route<'a> {
    client: &'a reqwest::Client,
    base: &'a str,
    headers: HeaderMap,
    /// The whole credential, held past the request for one job: redacting it
    /// back out of whatever the upstream says.
    ///
    /// **The whole credential and not the forwarded half.** This field used to
    /// be an `Option<&ForwardedCredential>`, which is `None` on the stored-key
    /// route — so the redaction below ran against nothing there, and a provider
    /// that quoted a deployment's own key back in a 401 body handed it to the
    /// caller verbatim. Carrying the credential itself makes the redaction path
    /// unreachable with a credential it does not scrub, because there is no
    /// arm [`TurnCredential::redact`] does not cover.
    credential: &'a TurnCredential,
}

#[async_trait]
impl FrontierClient for OpenAiResponsesClient {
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

        // Before the route is resolved, so a toolbox this client cannot restate
        // never reaches a credential, let alone a socket.
        let body = Self::body(quote, model)?;
        let mut route = self.route(&quote.credential, provider)?;
        for (name, value) in [
            ("session-id", &quote.session_id),
            ("thread-id", &quote.thread_id),
        ] {
            if let Some(value) = value {
                let value = HeaderValue::from_str(value).map_err(|_| {
                    FrontierError::Upstream(format!("invalid `{name}` request metadata"))
                })?;
                route.headers.insert(HeaderName::from_static(name), value);
            }
        }
        let response = route
            .client
            .post(format!("{}{}", route.base, self.responses_path))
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

/// A byte stream from the upstream, as [`FrontierChunk`]s.
///
/// Takes an owned [`TurnCredential`] rather than a borrow because the stream
/// outlives this call: it is handed to the engine, which reads it against a
/// deadline. That is the same clone the redaction needs anyway, and it is one
/// more live copy of the turn's credential for the length of one turn — the
/// cost of being able to redact an error that arrives mid-stream.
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
                    // Stop after the error: a decoder that has refused its
                    // input has no business being fed more of it.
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
///
/// A named function rather than an inline move because `unfold`'s closure has
/// to own it and `BoxStream` is not `Clone`; this is the one line that says so.
fn bytes_state(
    bytes: &mut BoxStream<'static, reqwest::Result<bytes::Bytes>>,
) -> BoxStream<'static, reqwest::Result<bytes::Bytes>> {
    std::mem::replace(bytes, futures::stream::empty().boxed())
}

/// The same error with any echoed credential removed.
///
/// Every error leaving this module goes through here or through
/// [`TurnCredential::redact`] directly. Two arms can carry an upstream's words
/// — [`FrontierError::Upstream`] and [`FrontierError::Status`] — and both are
/// scrubbed; the others are this client's own sentences and have nothing to
/// scrub. The match is exhaustive rather than a wildcard so that a variant
/// added later cannot join the list of things that carry a body without
/// somebody deciding it should.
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
///
/// `set_sensitive` is what Switchyard's `sensitive_header` does
/// (`backend.rs:292` @ `5341f71`): `hyper` consults it when deciding what to
/// put in HPACK's dynamic table and what to render in `Debug`. It is not a
/// substitute for the redaction above — it governs the *outbound* copy — and
/// both are needed because a credential can leak on the way out and on the way
/// back.
fn sensitive(value: &str) -> Option<HeaderValue> {
    let mut value = HeaderValue::from_str(value).ok()?;
    value.set_sensitive(true);
    Some(value)
}

/// A base URL with any trailing slash removed, so `{base}/responses` is one
/// slash rather than two — some gateways route on the exact path.
fn trim_base(base: String) -> String {
    base.trim_end_matches('/').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use roundhouse_core::control::{PresentedCredential, Secret};

    fn quote(credential: TurnCredential, wire_protocol: WireProtocol) -> FrontierQuote {
        FrontierQuote {
            previous_marker: crate::frontier::PreviousMarker::Unmarked,
            cache_lifetime: crate::anthropic_messages::CacheLifetime::Default,
            target: Target::Frontier {
                provider: "openai".into(),
                model: "flagship".into(),
            },
            wire_protocol,
            prompt: "how many tokens did that turn bill?".into(),
            session_id: None,
            thread_id: None,
            // Deliberately populated even though this client ignores it -- see
            // `the_segment_structure_does_not_reach_the_responses_wire`.
            segment_boundaries: vec![8, 20],
            segment_roles: Vec::new(),
            segment_items: Vec::new(),
            prompt_cache_key: "sess_openai".into(),
            expected_output_tokens: Some(512),
            // No client declared a ceiling on these fixtures, which is what
            // every internal caller looks like; see `output_token_cap`.
            output_token_cap: None,
            // Nor tools, so every other body assertion in this module is also a
            // control for "a quote with none sends no `tools` key".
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

    #[tokio::test]
    async fn a_dialect_this_client_cannot_serialize_is_refused_before_a_socket_is_opened() {
        // PROBE: the catalog and the composed client disagree. Sending anyway
        // would put a Responses body on an Anthropic route and let the upstream
        // decide, which is a fail-open with a mis-serialized request attached.
        let client = OpenAiResponsesClient::new().unwrap();
        let Err(error) = client
            .execute(&quote(
                TurnCredential::Stored(Secret::api_key("sk-proj-AAAA").unwrap()),
                WireProtocol::AnthropicMessages,
            ))
            .await
        else {
            panic!("a dialect this client cannot serialize must be refused")
        };
        assert!(
            matches!(
                &error,
                FrontierError::UnsupportedDialect { expected, got, target }
                    if *expected == "openai_responses"
                        && *got == "anthropic_messages"
                        && target == "openai/flagship"
            ),
            "{error}"
        );
    }

    #[tokio::test]
    async fn no_credential_is_a_refusal_and_never_an_anonymous_request() {
        let client = OpenAiResponsesClient::new().unwrap();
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
    fn the_body_carries_the_cache_key_and_the_usage_obligation_is_wired() {
        let body = OpenAiResponsesClient::body(&quote(TurnCredential::Absent, SPOKEN), "flagship")
            .expect("a quote with no tools cannot refuse");
        assert_eq!(body["model"], json!("flagship"));
        assert_eq!(body["stream"], json!(true));
        assert_eq!(body["prompt_cache_key"], json!("sess_openai"));
        assert_eq!(body["max_output_tokens"], json!(512));
        assert_eq!(body["store"], json!(false));
        assert_eq!(
            body["input"][0]["content"][0]["text"],
            json!("how many tokens did that turn bill?")
        );
        // Nothing added on this dialect, which is the point of asserting it:
        // the call is wired, and the day this catalog entry speaks Chat
        // Completions it starts adding `stream_options.include_usage` rather
        // than silently reporting nothing.
        assert!(body.get("stream_options").is_none());
    }

    /// **A declared ceiling outranks the pricing estimate; absent one, the
    /// estimate is kept.**
    ///
    /// The Responses half of M11.1's F1. This client's shipped semantics are
    /// preserved on purpose — `max_output_tokens` still falls back to
    /// `expected_output_tokens`, because a Responses turn with no ceiling at
    /// all can outrun the deadline the deployment prices against, and no
    /// Responses serve surface declares a cap today, so the fallback *is* the
    /// production path. What changes is only the precedence, and the second
    /// assertion is the one that would have been wrong before the split.
    #[test]
    fn a_declared_ceiling_outranks_the_pricing_estimate() {
        let mut quote = quote(TurnCredential::Absent, SPOKEN);
        assert_eq!(
            OpenAiResponsesClient::body(&quote, "flagship").unwrap()["max_output_tokens"],
            json!(512),
            "with no declared cap this client keeps the estimate it shipped with"
        );

        quote.output_token_cap = Some(64_000);
        assert_eq!(
            OpenAiResponsesClient::body(&quote, "flagship").unwrap()["max_output_tokens"],
            json!(64_000),
            "the client asked for 64 000 tokens; a 512-token pricing estimate is \
             not an answer to that question"
        );
    }

    /// The client's tools ride out verbatim, and absent means no key.
    ///
    /// The Responses half of M11.2's tool-definition threading. Same ruling and
    /// same reasoning as the Messages client's — the quote is transport, the
    /// bytes are the client's — and the payload is chosen to be lossy under any
    /// typed projection: a `freeform` tool with a grammar rather than a schema,
    /// and a `tool_choice` naming a specific function rather than a bare string.
    #[test]
    fn the_clients_tools_and_tool_choice_travel_verbatim_or_not_at_all() {
        let tools = json!([
            {
                "type": "function",
                "name": "shell",
                "parameters": { "type": "object", "properties": { "cmd": { "type": "string" } } },
                "strict": false,
            },
            { "type": "custom", "name": "apply_patch", "format": { "type": "grammar" } },
        ]);
        let tool_choice = json!({ "type": "function", "name": "shell" });

        // Declared *in this dialect*, which is what makes "verbatim" the
        // contract here: a surface that spoke another dialect gets a faithful
        // restatement instead, pinned by
        // `an_anthropic_shaped_toolbox_is_restated_in_this_dialect_before_it_is_sent`.
        let with_tools = declaring(SPOKEN, tools.clone(), Some(tool_choice.clone()));
        let body = OpenAiResponsesClient::body(&with_tools, "flagship")
            .expect("a same-dialect toolbox is forwarded, never examined");
        assert_eq!(body["tools"], tools);
        assert_eq!(body["tool_choice"], tool_choice);

        // CONTROL: nothing declared, no key at all — which is what every
        // internal caller sends and what this client sent before M11.2.
        let bare = OpenAiResponsesClient::body(&quote(TurnCredential::Absent, SPOKEN), "flagship")
            .expect("no tools, nothing to refuse");
        assert!(bare.get("tools").is_none());
        assert!(bare.get("tool_choice").is_none());
    }

    /// **F1, this client's half: a toolbox declared on the *other* dialect is
    /// restated before it is sent, never forwarded and never thinned.**
    ///
    /// The scenario the review found, in its shipped form: a Claude Code turn
    /// arrives on the Messages surface with twenty-four
    /// `{name, description, input_schema}` declarations, and routing sends it to
    /// one of `catalog.example.json`'s four `openai_responses` entries because
    /// that entry is cheaper. `plan` reads no dialect, `frontier_quote` copies the
    /// client's raw JSON onto the quote, and this client used to put whatever
    /// `tools` held under the wire body's `"tools"` key unexamined — so the
    /// upstream got a tool array with no `type` and no `parameters`, 400'd, and
    /// the failover repeated it on the next Responses candidate.
    #[test]
    fn an_anthropic_shaped_toolbox_is_restated_in_this_dialect_before_it_is_sent() {
        let anthropic_shaped = json!([{
            "name": "Grep",
            "description": "search",
            "input_schema": { "type": "object", "properties": { "pattern": { "type": "string" } } },
        }]);
        let body = OpenAiResponsesClient::body(
            &declaring(
                WireProtocol::AnthropicMessages,
                anthropic_shaped.clone(),
                Some(json!({ "type": "any" })),
            ),
            "flagship",
        )
        .expect("a plain function tool restates faithfully");

        assert_eq!(
            body["tools"],
            json!([{
                "type": "function",
                "name": "Grep",
                "description": "search",
                "parameters": {
                    "type": "object",
                    "properties": { "pattern": { "type": "string" } },
                },
            }]),
            "the Responses wire requires `type: function` and spells the schema \
             `parameters`; Anthropic's spelling is a 400 on every tool-using turn"
        );
        assert_eq!(body["tool_choice"], json!("required"));
        assert_ne!(
            body["tools"], anthropic_shaped,
            "and it is emphatically not what the client sent"
        );

        // PROBE: an Anthropic server tool, which roundhouse cannot run on
        // OpenAI's behalf and must not silently drop -- a model told about a
        // smaller toolbox than the client declared is the failure nobody debugs.
        let error = OpenAiResponsesClient::body(
            &declaring(
                WireProtocol::AnthropicMessages,
                json!([{ "type": "web_search_20250305", "name": "web_search", "max_uses": 5 }]),
                None,
            ),
            "flagship",
        )
        .expect_err("a server tool has no Responses spelling");
        assert!(
            matches!(&error, FrontierError::UntranslatableTools { tool, from, to }
                if tool == "web_search"
                    && *from == "anthropic_messages"
                    && *to == "openai_responses"),
            "{error}"
        );
    }

    /// **P3: the outbound body names only fields OpenRouter's schema has.**
    ///
    /// The same client now serves OpenAI's endpoint and OpenRouter's, and their
    /// `ResponsesRequest` schemas are not the same set. OpenRouter's has no
    /// `stream_options` and no `client_metadata`
    /// (read from its `openapi.json` on 2026-08-24), and whether it *rejects* an unknown
    /// top-level field or ignores it is untested — the route authenticates
    /// before it validates, so an unauthenticated probe cannot reach the
    /// validator. Sending only what both schemas name is what makes that open
    /// question not matter.
    ///
    /// A whitelist rather than a blacklist, because the failure this guards is
    /// somebody *adding* a field: a deny-list of two names would stay green
    /// while a third arrived.
    #[test]
    fn the_outbound_body_names_only_fields_both_responses_schemas_have() {
        let body = OpenAiResponsesClient::body(&quote(TurnCredential::Absent, SPOKEN), "kimi-k3")
            .expect("no tools, nothing to refuse");
        let sent: Vec<&str> = body
            .as_object()
            .expect("the body is an object")
            .keys()
            .map(String::as_str)
            .collect();
        for field in &sent {
            assert!(
                matches!(
                    *field,
                    "model"
                        | "stream"
                        | "input"
                        | "prompt_cache_key"
                        | "max_output_tokens"
                        | "store"
                ),
                "`{field}` is not a field OpenRouter's ResponsesRequest names; a request \
                 carrying it may be rejected outright by a provider this client now serves"
            );
        }
        // The two codex sends that OpenRouter's schema does not have, named
        // rather than merely absent from the list above — this is the
        // assertion a future edit has to argue with.
        assert!(body.get("stream_options").is_none());
        assert!(body.get("client_metadata").is_none());
        // And the two constraints its schema states outright: `store` is
        // `const: false`, and a non-null `previous_response_id` is a 400.
        assert_eq!(body["store"], json!(false));
        assert!(body.get("previous_response_id").is_none());
    }

    /// **The control for R3: the quote grew a field and this client's wire
    /// output did not move a byte.**
    ///
    /// `segment_boundaries` exists for one dialect — Anthropic, which caches
    /// nothing without an explicit breakpoint. The Responses API caches on a
    /// steering key instead, so re-blocking the prompt here would change what
    /// this upstream is sent for no benefit at all, and would break the one
    /// property every other target relies on: the prompt a provider receives is
    /// the exact string `turn_id_for` hashed. An additive field that quietly
    /// altered an existing client's request would be the worst possible way to
    /// discover that.
    #[test]
    fn the_segment_structure_does_not_reach_the_responses_wire() {
        let mut structured = quote(TurnCredential::Absent, SPOKEN);
        structured.segment_boundaries = vec![4, 11, 26];
        let mut flat = structured.clone();
        flat.segment_boundaries.clear();

        assert_eq!(
            OpenAiResponsesClient::body(&structured, "flagship").unwrap(),
            OpenAiResponsesClient::body(&flat, "flagship").unwrap(),
            "the Responses body must be byte-identical whether or not the quote \
             knows its item boundaries"
        );
        // And it is still one flat string in one message, not a block list.
        let body = OpenAiResponsesClient::body(&structured, "flagship").unwrap();
        assert_eq!(body["input"][0]["content"].as_array().unwrap().len(), 1);
        assert_eq!(body["input"][0]["content"][0]["text"], json!(flat.prompt));
    }

    #[test]
    fn a_provider_definition_moves_the_route_and_rides_its_own_headers() {
        // The registry's case: one client type, two origins that do not agree
        // on where the route lives or what they want to be told about the
        // caller.
        let client = OpenAiResponsesClient::with_bases(
            "https://gateway.test/openai",
            "https://gateway.test/openai",
        )
        .unwrap()
        .with_responses_path("/v1/responses")
        .with_extra_headers([("X-OpenRouter-Title".to_string(), "roundhouse".to_string())])
        .unwrap();
        assert_eq!(client.responses_path, "/v1/responses");

        let stored = TurnCredential::Stored(Secret::api_key("sk-or-v1-ZZZZ").unwrap());
        let route = client.route(&stored, "openrouter").unwrap();
        assert_eq!(route.headers["x-openrouter-title"], "roundhouse");
        assert_eq!(
            route.headers[reqwest::header::AUTHORIZATION],
            "Bearer sk-or-v1-ZZZZ"
        );

        // PROBE: a definition that tries to supply its own `Authorization`.
        // The credential is applied after the static headers, so the file
        // cannot decide whose money a turn spends — which is the one thing a
        // non-credential file must never be able to do.
        let hijack = OpenAiResponsesClient::new()
            .unwrap()
            .with_extra_headers([(
                "authorization".to_string(),
                "Bearer not-the-key".to_string(),
            )])
            .unwrap();
        assert_eq!(
            hijack.route(&stored, "openrouter").unwrap().headers[reqwest::header::AUTHORIZATION],
            "Bearer sk-or-v1-ZZZZ",
            "the resolved credential must win over anything the catalog file says"
        );

        // A header the HTTP stack cannot carry is a boot-time refusal rather
        // than a request that silently goes out without it.
        assert!(
            OpenAiResponsesClient::new()
                .unwrap()
                .with_extra_headers([("not a header".to_string(), "x".to_string())])
                .is_err()
        );
    }

    #[test]
    fn the_two_auth_modes_choose_different_origins_and_different_clients() {
        let client = OpenAiResponsesClient::with_bases(
            "https://api.example.test/v1/",
            "https://seat.example.test",
        )
        .unwrap();

        let stored = TurnCredential::Stored(Secret::api_key("sk-proj-ZZZZ").unwrap());
        let byok = client.route(&stored, "openai").unwrap();
        assert_eq!(
            byok.base, "https://api.example.test/v1",
            "trailing slash trimmed"
        );
        assert!(
            matches!(byok.credential, TurnCredential::Stored(_)),
            "the route carries the whole credential, so the redaction path \
             cannot be reached with one it does not scrub"
        );
        assert_eq!(
            byok.headers[reqwest::header::AUTHORIZATION],
            "Bearer sk-proj-ZZZZ"
        );
        assert!(
            byok.headers[reqwest::header::AUTHORIZATION].is_sensitive(),
            "the HTTP stack must not render this in its own diagnostics"
        );

        let bearer = "Bearer eyJhbGciOiJub25lIn0.e30.seat-token";
        let forwarded = TurnCredential::Forwarded(
            PresentedCredential::captured(|name| match name {
                "authorization" => Some(bearer.to_string()),
                "chatgpt-account-id" => Some("acct-777".to_string()),
                _ => None,
            })
            .unwrap()
            .for_provider("openai")
            .unwrap(),
        );
        let seat = client.route(&forwarded, "openai").unwrap();
        assert_eq!(seat.base, "https://seat.example.test");
        assert!(matches!(seat.credential, TurnCredential::Forwarded(_)));
        assert_eq!(seat.headers[reqwest::header::AUTHORIZATION], bearer);
        assert_eq!(seat.headers["chatgpt-account-id"], "acct-777");
        // The two routes are different `reqwest::Client`s, so a forwarded
        // credential never rides a redirect-following connection and never
        // shares a pool with the deployment's own key.
        assert!(
            !std::ptr::eq(byok.client, seat.client),
            "the forwarded route must not use the redirect-following client"
        );
    }
}

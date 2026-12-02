// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The catalog's `message_layout` reaches the request.
//!
//! A client cannot ask the catalog, so the layout travels on the quote as
//! `segment_roles`: one role per segment for a `per_role` target, empty for a
//! `single` one; and as `segment_items`: one log item per segment for a
//! `tool_blocks` target, empty otherwise. This binary owns the engine half of that join; what
//! `AnthropicMessagesClient::body` builds from the field is asserted in
//! `roundhouse-fleet`.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;

use roundhouse_core::context::ByteTokenizer;
use roundhouse_core::ids::{SessionId, TurnId};
use roundhouse_core::item::{Item, ItemContent, Role};
use roundhouse_core::routing::AffinityPolicy;
use roundhouse_core::store::MemoryStore;
use roundhouse_fleet::{
    EchoFrontierClient, FrontierClient, FrontierClients, FrontierError, FrontierQuote,
    FrontierStream, MessageLayout, StaticFrontierCatalog, WireProtocol,
};
use roundhouse_server::test_support::frontier_spec;
use roundhouse_server::{
    Admission, EchoLocalExecutor, Engine, EngineConfig, LocalExecutor, TurnHistory, TurnInput,
};

/// A client that keeps every quote it was handed and then answers normally.
struct RecordingClient {
    inner: EchoFrontierClient,
    seen: Mutex<Vec<FrontierQuote>>,
}

#[async_trait]
impl FrontierClient for RecordingClient {
    async fn execute(&self, quote: &FrontierQuote) -> Result<FrontierStream, FrontierError> {
        self.seen
            .lock()
            .expect("no panic holds this")
            .push(quote.clone());
        self.inner.execute(quote).await
    }
}

/// The quote the engine built for the second turn of a session on a catalog
/// whose one Messages entry has `layout`. Two turns, so the log holds a user
/// item, the first turn's assistant answer, and a new user item.
async fn second_turn_quote(layout: MessageLayout) -> FrontierQuote {
    let mut spec = frontier_spec("anthropic", "hy4-flash", WireProtocol::AnthropicMessages);
    spec.message_layout = layout;
    let recorder = Arc::new(RecordingClient {
        inner: EchoFrontierClient::new("frontier answer"),
        seen: Mutex::new(Vec::new()),
    });
    let clients = FrontierClients::keyed(
        [(
            "anthropic".to_string(),
            Arc::clone(&recorder) as Arc<dyn FrontierClient>,
        )]
        .into_iter()
        .collect(),
    );
    let engine = Engine::with_provider_clients(
        Arc::new(MemoryStore::new()),
        ByteTokenizer,
        Arc::new(EchoLocalExecutor::new("local answer")) as Arc<dyn LocalExecutor>,
        StaticFrontierCatalog::new(vec![spec]),
        Arc::new(clients),
        Arc::new(AffinityPolicy::new()),
        EngineConfig {
            turn_deadline_ms: 5_000,
            ..EngineConfig::default()
        },
    );

    let session_id = SessionId::generate();
    engine
        .create_session(&session_id)
        .await
        .expect("the session opens");
    for (turn, text) in [("t1", "fix the parser"), ("t2", "now add a test")] {
        engine
            .run_turn(
                &session_id,
                TurnId::new(turn),
                TurnInput {
                    history: TurnHistory::Reference,
                    items: vec![Item::user_text(text)],
                    declared_baseline: None,
                    output_token_cap: None,
                    tools: None,
                    tool_choice: None,
                    tools_dialect: Some(WireProtocol::AnthropicMessages),
                },
                &Admission::open(),
            )
            .await
            .expect("the turn is served");
    }

    let seen = recorder.seen.lock().expect("no panic holds this");
    assert_eq!(seen.len(), 2, "each turn dispatched exactly once");
    seen[1].clone()
}

/// A `per_role` target gets one role per segment, each naming the item its
/// segment renders. A list one short or shifted by one would put an item's
/// text under its neighbour's role and still rejoin byte-exactly, so the
/// alignment is checked against the segments themselves.
#[tokio::test]
async fn a_per_role_target_is_dispatched_a_role_for_every_segment() {
    let quote = second_turn_quote(MessageLayout::PerRole).await;

    let segments = quote.segments().expect("the engine's own boundaries");
    assert_eq!(
        quote.segment_roles,
        vec![Role::User, Role::Assistant, Role::User],
        "the log is the first request, its answer, and the second request"
    );
    assert_eq!(quote.segment_roles.len(), segments.len());
    for (segment, role) in segments.iter().zip(&quote.segment_roles) {
        assert!(
            segment.starts_with(&format!("<|{}|>", role.as_str())),
            "segment {segment:?} is labelled {role:?}"
        );
    }
    assert!(quote.segment_items.is_empty(), "{:?}", quote.segment_items);
}

/// A `tool_blocks` target gets the log item of every segment, and no roles:
/// the items carry their own. Each item must render to its segment, because
/// the client builds blocks from the items only where they say the same
/// bytes the turn id was computed over.
#[tokio::test]
async fn a_tool_blocks_target_is_dispatched_the_item_of_every_segment() {
    let quote = second_turn_quote(MessageLayout::ToolBlocks).await;

    assert!(quote.segment_roles.is_empty(), "{:?}", quote.segment_roles);
    let segments = quote.segments().expect("the engine's own boundaries");
    assert_eq!(quote.segment_items.len(), segments.len());
    assert_eq!(quote.segment_items[0], Item::user_text("fix the parser"));
    assert_eq!(quote.segment_items[2], Item::user_text("now add a test"));
    assert!(
        quote.segment_items[1].role == Role::Assistant
            && matches!(quote.segment_items[1].content, ItemContent::Text { .. }),
        "the first turn's answer: {:?}",
        quote.segment_items[1]
    );
    for (segment, item) in segments.iter().zip(&quote.segment_items) {
        assert_eq!(
            *segment,
            item.render(),
            "item {item:?} renders to its segment"
        );
    }
}

/// **CONTROL.** A `single` target, which is every catalog entry that does not
/// say otherwise, gets no roles and no items, and so the one-message body.
#[tokio::test]
async fn a_single_layout_target_is_dispatched_no_roles() {
    let quote = second_turn_quote(MessageLayout::Single).await;

    assert!(quote.segment_roles.is_empty(), "{:?}", quote.segment_roles);
    assert!(quote.segment_items.is_empty(), "{:?}", quote.segment_items);
    assert_eq!(
        quote.segments().expect("the engine's own boundaries").len(),
        3,
        "the same three-item log as the per-role case"
    );
}

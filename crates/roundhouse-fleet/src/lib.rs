// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Execution backends: the local Dynamo fleet and frontier providers.
//!
//! This crate owns every transport, so `roundhouse-core` stays testable without
//! a network. Its job is to turn each available target into a priced
//! [`Candidate`](roundhouse_core::routing::Candidate) and then execute whatever
//! the policy picks.
//!
//! [`LocalFleet`] is the seam that keeps the embedded and out-of-process
//! selection services interchangeable. The embedded implementation calls
//! Dynamo's `SelectionService` directly — every HTTP endpoint of
//! `dynamo.select_service` exists as a plain async method, so embedding removes
//! both the TCP round trip and the JSON serialization of the prompt. That
//! serialization is the dominant per-call cost for long agentic contexts, which
//! is precisely the case this design targets.

pub mod anthropic_messages;
pub mod frontier;
pub mod local;
pub mod openai_responses;
/// TypeSafe transport for the server's opt-in background classification runtime.
pub mod typesafe;
pub mod usage;

/// The Anthropic client's own `DEFAULT_API_BASE` and `DEFAULT_PASS_THROUGH_BASE`
/// are deliberately *not* re-exported here: they collide by name with the
/// Responses client's, and a crate root where `DEFAULT_API_BASE` means whichever
/// dialect was imported first is a composition root waiting to point the wrong
/// transport at the wrong origin. Reach them through the module.
pub use anthropic_messages::{
    ANTHROPIC_VERSION, AnthropicMessagesClient, DEFAULT_MAX_TOKENS, DEFAULT_MESSAGES_PATH,
};
pub use frontier::{
    CacheLifetimeError, EchoFrontierClient, FrontierChunk, FrontierClient, FrontierClients,
    FrontierError, FrontierModelSpec, FrontierQuote, FrontierStream, MarkerPlacement,
    MessageLayout, PreviousMarker, StaticFrontierCatalog,
};
pub use local::{
    EmbeddedFleet, FleetError, FleetQuery, LocalFleet, LocalQuote, Reservation, WorkerRegistration,
};
pub use openai_responses::{
    DEFAULT_API_BASE, DEFAULT_PASS_THROUGH_BASE, DEFAULT_RESPONSES_PATH, OpenAiResponsesClient,
};
pub use usage::WireProtocol;

/// Re-exported so callers can configure and own the embedded service without
/// depending on `dynamo-kv-router` directly.
pub use dynamo_kv_router::config::KvRouterConfig;
pub use dynamo_kv_router::services::selection::{SelectionService, SelectionServiceBuilder};

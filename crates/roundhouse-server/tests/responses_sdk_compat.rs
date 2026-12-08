// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OpenAI Responses SDK compatibility checks for `/v1/responses`.
//!
//! Clients built on `@openai/agents` (such as WorkBuddy Code CLI) send
//! `EasyInputMessage` items without `"type": "message"`, track streaming items
//! by `output_index`, and read `response.output` (with assistant message
//! `status`) out of `response.completed`.

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::header::CONTENT_TYPE;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use roundhouse_core::context::ByteTokenizer;
use roundhouse_core::routing::AffinityPolicy;
use roundhouse_core::store::MemoryStore;
use roundhouse_server::{
    ControlPlane, Conversations, EchoLocalExecutor, Engine, EngineConfig, responses_router,
};

mod common;
use common::{Scripted, ToolCallingFrontierClient, frontier_catalog};

fn surface_calling(script: Vec<Scripted>) -> (Router, Arc<MemoryStore>) {
    let store = Arc::new(MemoryStore::new());
    let engine = Arc::new(Engine::new(
        Arc::clone(&store),
        ByteTokenizer,
        Arc::new(EchoLocalExecutor::new("local answer")),
        frontier_catalog(),
        Arc::new(ToolCallingFrontierClient::new(script, None)),
        Arc::new(AffinityPolicy::new()),
        EngineConfig::default(),
    ));
    (
        responses_router(
            ControlPlane::open(),
            engine,
            Arc::clone(&store),
            Arc::new(Conversations::new()),
        ),
        store,
    )
}

async fn post_responses(app: &Router, session_id: &str, body: Value) -> (StatusCode, Vec<Value>) {
    let request = Request::builder()
        .method("POST")
        .uri("/v1/responses")
        .header(CONTENT_TYPE, "application/json")
        .header("session-id", session_id)
        .body(Body::from(body.to_string()))
        .expect("valid request");
    let response = app.clone().oneshot(request).await.expect("router responds");
    let status = response.status();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body reads")
        .to_bytes();
    let text = String::from_utf8_lossy(&bytes);
    let events = text
        .split("\n\n")
        .filter_map(|block| {
            let data = block
                .lines()
                .filter_map(|line| line.strip_prefix("data:"))
                .map(str::trim)
                .collect::<Vec<_>>()
                .join("\n");
            (!data.is_empty()).then(|| serde_json::from_str::<Value>(&data).expect("valid json"))
        })
        .collect();
    (status, events)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn standard_sdk_easy_input_and_completed_output_stream() {
    let (app, _store) = surface_calling(vec![
        Scripted::Text("checking "),
        Scripted::Text("files"),
        Scripted::Call {
            id: "call_1",
            name: "Read",
            arguments: r#"{"file_path":"a.py"}"#.into(),
        },
    ]);

    let (status, events) = post_responses(
        &app,
        "wb-sdk-sess-1",
        json!({
            "model": "hy4-flash",
            "instructions": "be concise",
            "input": [{ "role": "user", "content": "read a.py" }],
            "tools": [{
                "type": "function",
                "name": "Read",
                "description": "Read a file",
                "parameters": { "type": "object", "properties": {} }
            }],
            "stream": true
        }),
    )
    .await;

    assert_eq!(
        status,
        StatusCode::OK,
        "EasyInputMessage without `type` must be accepted: {events:#?}"
    );

    let created = events
        .iter()
        .find(|e| e["type"] == "response.created")
        .expect("response.created emitted");
    assert_eq!(created["response"]["status"], json!("in_progress"));
    assert_eq!(created["response"]["output"], json!([]));

    let added_msgs: Vec<&Value> = events
        .iter()
        .filter(|e| e["type"] == "response.output_item.added" && e["item"]["type"] == "message")
        .collect();
    assert_eq!(added_msgs.len(), 1);
    assert_eq!(added_msgs[0]["output_index"], json!(0));
    assert_eq!(added_msgs[0]["item"]["status"], json!("in_progress"));

    let text_deltas: Vec<&Value> = events
        .iter()
        .filter(|e| e["type"] == "response.output_text.delta")
        .collect();
    assert!(!text_deltas.is_empty());
    for delta in &text_deltas {
        assert_eq!(delta["output_index"], json!(0));
        assert_eq!(delta["content_index"], json!(0));
    }

    let done_msg = events
        .iter()
        .find(|e| e["type"] == "response.output_item.done" && e["item"]["type"] == "message")
        .expect("message done emitted");
    assert_eq!(done_msg["output_index"], json!(0));
    assert_eq!(done_msg["item"]["status"], json!("completed"));
    assert_eq!(
        done_msg["item"]["content"][0]["text"],
        json!("checking files")
    );

    let added_call = events
        .iter()
        .find(|e| e["type"] == "response.output_item.added" && e["item"]["type"] == "function_call")
        .expect("call added emitted");
    assert_eq!(added_call["output_index"], json!(1));

    let arg_delta = events
        .iter()
        .find(|e| e["type"] == "response.function_call_arguments.delta")
        .expect("call args delta emitted");
    assert_eq!(arg_delta["output_index"], json!(1));

    let done_call = events
        .iter()
        .find(|e| e["type"] == "response.output_item.done" && e["item"]["type"] == "function_call")
        .expect("call done emitted");
    assert_eq!(done_call["output_index"], json!(1));

    let completed = events
        .iter()
        .find(|e| e["type"] == "response.completed")
        .expect("response.completed emitted");
    assert_eq!(completed["response"]["status"], json!("completed"));
    let output = completed["response"]["output"]
        .as_array()
        .expect("response.completed must carry a `response.output` array");
    assert_eq!(
        output.len(),
        2,
        "both message and tool call in order: {output:#?}"
    );
    assert_eq!(output[0]["type"], json!("message"));
    assert_eq!(output[0]["role"], json!("assistant"));
    assert_eq!(output[0]["status"], json!("completed"));
    assert_eq!(output[0]["content"][0]["text"], json!("checking files"));
    assert_eq!(output[1]["type"], json!("function_call"));
    assert_eq!(output[1]["call_id"], json!("call_1"));
    assert_eq!(output[1]["name"], json!("Read"));
    assert_eq!(output[1]["arguments"], json!(r#"{"file_path":"a.py"}"#));
}

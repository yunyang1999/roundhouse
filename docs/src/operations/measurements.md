# Measurements

This chapter records measured numbers with their setup, source, and revision, and what each number does not prove. Roundhouse was in the request path only for the last section, on message layout.

## Local prefix-cache reuse on Dynamo and vLLM

This measurement shows how much of each prompt a local vLLM worker behind Dynamo serves from its prefix cache on a replayed agentic session. The client called the Dynamo frontend directly.

Source: the branch `origin/ai/charming-hypatia-vtpz0y` at commit `6756c85`, files `use-cases/cache-aware-routing/README.md` ("Local tier") and `use-cases/cache-aware-routing/DYNAMO_LOCAL_SERVING.md`. That branch is not merged, so its replay script `run_local.py` and its single-GPU `serve_model.sh` are not on `main`. Read them from that commit to repeat the run.

Setup:

| Item | Value |
|---|---|
| Hardware | 1x NVIDIA H100 80GB |
| Dynamo | `ai-dynamo/dynamo` built from source at `ac7b7513790ef1d619b46f805aea03c9f21200ba` (the revision that the Roundhouse `Cargo.toml` pins) |
| Backend | vLLM 0.26.0 and torch 2.11.0, installed by `uv pip install -e '.[vllm]'` |
| Model | `Qwen/Qwen2.5-Coder-32B-Instruct`, `TP=1`, `BLOCK_SIZE=64`, `--enable-prefix-caching` |
| Workload | One `corpus.md` of about 1,000 tokens plus 20 turns from `turns.jsonl`, replayed against `/v1/chat/completions` of Dynamo |
| Metric | `usage.prompt_tokens_details.cached_tokens` as vLLM reports it. This is the prefix-cache block match of vLLM, not an estimate. |
| Date | 2026-09-23 |

Results:

| Session | Turn | Input tokens | Cached tokens | Cached share |
|---|---|---|---|---|
| 1 | 1 | 1490 | 0 | 0.0% |
| 1 | 2 | 1539 | 1472 | 95.6% |
| 1 | 20 | 2833 | 2752 | 97.1% |
| 1 | all 20 | | | 93.6% of input |
| 2 | 1 | 1490 | 1472 | 98.8% |

Two effects show:

- **Reuse within a session.** Turn 1 is cold. From turn 2, each turn reads the prefix that the previous turn wrote.
- **Reuse across sessions.** Session 2 opens warm, because the corpus prefix is still resident from session 1.

The cached counts (1472, 2752) are multiples of 64, the block size. The source does not state that as the cause.

What this does not prove:

- It is not a Roundhouse routing test. The server binary attaches no local fleet, so Roundhouse cannot dispatch a turn to this worker.
- It is not a multi-GPU or tensor-parallel test. Only `TP=1` was run.
- It is not a KV-event-stream test. The numbers come from the HTTP usage of vLLM. Nothing subscribed to the ZMQ KV-event stream on port 20080, so the block-hash indexing of `EmbeddedFleet` was not exercised.

## Qwen2.5-Coder-32B capacity on one H100 80GB

Same source, setup, and date as the previous section, with the vLLM default `gpu_memory_utilization` and `max_model_len=32768`.

| Item | Value |
|---|---|
| Weight load | 61.04 GiB in 11 s, from local ext4 disk |
| KV cache budget | 9.97 GiB, which is 40,832 tokens |
| Maximum concurrency at `max_model_len=32768` | 1.25x |
| Steady-state GPU memory | about 76.9 of 81.6 GB used, about 4.2 GB free |
| Weights on disk | about 62 GB of bf16 safetensors |
| `maturin develop --uv` build of the Dynamo bindings | about 3.5 min |

The 32B model fits with almost no headroom. At 1.25x concurrency, the GPU can barely serve two full-length requests of 32K tokens at once. That is enough for one session at a time with a corpus of about 1,000 tokens. For real concurrency on one GPU, `Qwen/Qwen2.5-Coder-14B-Instruct` (about 28 GB of weights) leaves more KV headroom.

## TypeSafe Jev routing benchmark

This is the only published routing evidence for the TypeSafe Jev classifier. It is part of the reason that the [routing learner](../concepts/routing-learner.md#cold-start-prior-from-classifier-tier-answers) uses Jev answers only as features and a small cold-start prior.

Source: `pst2154/Typesafe_Testing` at commit `84facd7` (branch `benchmark/typesafe-sol-classification`), three commits dated 2026-09-16. This project did not run it, and no call from this project reached the TypeSafe API.

Setup:

- The inputs are single sentences, the longest about 20 words. No case carries a conversation, a tool result, a system prompt, or code.
- The labels are handler classes (`deterministic_tool`, `small_model`, `reasoning_model`, `human_review`) that one person wrote. Accuracy means agreement with that label.
- Jev gets `{"request": text}` as its state and one `choice` question named `route`.
- Latency is hosted end to end, with queueing and serving configuration included.
- The Qwen baseline generates JSON text. Nobody ran it as a single prefill with constrained decoding or option logprobs.

Results:

| Benchmark | Cases | Jev | Baseline |
|---|---|---|---|
| Classification against `SOL` (a hosted LLM baseline named so in the report) | 46: 28 ordinary, 12 adversarial, 6 ambiguous | 38/40 (95.0%), mean 237 ms | 40/40, mean 2,464 ms |
| Routing against Llama 3.2 1B | 36, 32 scored | 32/32, mean 236 ms | 5/32, mean 4,783 ms, valid JSON on 24 of 36 |
| Routing against Qwen3.8-27B, two runs | 36 per run | 64/64, mean 228 ms, p95 260 ms | 64/64, mean 1,887 ms, p95 5,642 ms |

Other observations from the same reports:

- The mean certainty of Jev fell from 0.951 on ordinary cases to 0.756 on adversarial cases and 0.673 on ambiguous cases. The self-reported confidence of `SOL` stayed at 0.99 on adversarial cases.
- The one adversarial miss of Jev returned 0.54 against a 0.50 threshold, with certainty 0.08. A confidence floor catches that case.
- Jev and Qwen disagreed only on the four ambiguous cases.

Reading: against a 27B general model, accuracy is a tie, and the measured advantage of Jev is latency only. No case measures whether the routed handler did the task. So the benchmark does not show that routing by this classification improves function, cost, or time to solution.

A separate TypeSafe cookbook on skill suggestions (docs.typesafe.ai, read 2026-09-17) reports that over 488 requests, suggestions fixed 37 turns and broke 7 that the agent had right. A confident wrong hint is worse than no hint.

## Endpoint picker cost at agentic request shapes

The Kubernetes Gateway API Inference Extension routes each request through an out-of-process Endpoint Picker (EPP) over Envoy ext-proc, and the EPP buffers the whole request body before it decides. Upstream projects measured where that cost goes. Roundhouse did not.

Scheduler latency, from `gateway-api-inference-extension` one commit before `a70292c` (`site-src/guides/epp-configuration/resource-tuning.md:22-34`):

| Item | Value |
|---|---|
| Tool | `inference-perf` |
| Model and server | Qwen3-32B on vLLM, streaming completions |
| Workload | Shared prefix, prompts of about 60 + 12 tokens, staged ramp from 1 to 5000 QPS |
| EPP container | Requests 4 CPU cores and 8 GiB, memory limit 16 GiB, no CPU limit |
| Result | p90 scheduler latency within 100 ms at every stage |

This covers the scheduler only. It does not cover the ext-proc round trip or body buffering.

EPP sizing, from `llm-d/llm-d-router` at `e051872` (`docs/operations.md`), for benchmarks described as agentic at 100k input and 1k output tokens:

| Item | Value |
|---|---|
| Rule of thumb | 0.5 to 1.0 CPU cores per request per second |
| Peak at 50 requests per second | 17.5 to 20.3 cores, 3.7 to 5.2 GiB |
| Co-located Envoy alone at 100 requests per second | about 8 cores |
| Idle EPP at 100 model-server pods | about 7.5 cores, from metric scraping alone |
| Scheduler P50 | 0.1 to 0.2 ms |
| Active-Active throughput, 1 to 4 replicas | 1.0x, 2.0x, 2.7x, 3.5x |

Reading: the routing decision is almost free. The cost is buffering, parsing, and prefix-hashing the body, which an embedded selection service avoids (see [Routing and the selection service](../concepts/routing.md)). Active-Active replicas keep flow-control and prefix state per replica. Upstream says to avoid Active-Active with approximate prefix routing, because the partitioned state lowers prefix-cache hit rates.

## Message layout and cache reads on Tencent TokenHub

This measurement shows what a provider's prompt cache reads under the message layouts of the Messages client, and what one model does with earlier tool calls that it reads as text. Roundhouse was in the request path. See [Message layout on Anthropic Messages](../guides/catalog.md#message-layout-on-anthropic-messages) for the setting.

Source: runs on 2026-11-28 and 2026-11-29 against Roundhouse at `4a0ea46` with the `message_layout` change applied. The recording proxy and the replay script are not in this tree.

Setup:

| Item | Value |
|---|---|
| Endpoint | Tencent TokenHub, `https://tokenhub.tencentmaas.com/v1/messages`, Anthropic Messages dialect |
| Models | `hy4-flash` and `hy4` (Hunyuan). `deepseek-v4.1-flash` and `kimi-k3.1-pro` as controls. |
| Client | Claude Code 2.1.332, headless, with the Read, Edit, Write, Glob, and Grep tools |
| Workload | One bug-fix task on a two-file Python project. Roundhouse sent three upstream requests of about 12,700, 13,300, and 13,800 input tokens. |
| Instrument | A recording proxy between Roundhouse and TokenHub. It stores each request body and the `usage` object of each response. |
| Metric | `cache_read_input_tokens` as the provider reports it |

### Replay of one recorded session

The three request bodies of one session, sent on the `single` layout, were replayed against each model in the `single` and `per_role` layouts. The `per_role` replay holds the same blocks in the same order, split into a new message where the wire role changes. Each replay changed a few bytes of the first block, so that it did not read the cache of the replay before it.

| Model | Layout | Messages in request 2 and 3 | Cache read, request 2 | Cache read, request 3 |
|---|---|---|---|---|
| `hy4-flash` | `single` | 1, 1 | 0 | 0 |
| `hy4-flash` | `per_role` | 3, 5 | 12,544 | 13,312 |
| `hy4` | `single` | 1, 1 | 768 | 704 |
| `hy4` | `per_role` | 3, 5 | 12,608 | 13,248 |
| `deepseek-v4.1-flash` | `single` | 1, 1 | 12,928 | 13,568 |
| `deepseek-v4.1-flash` | `per_role` | 3, 5 | 12,928 | 13,568 |
| `kimi-k3.1-pro` | `single` | 1, 1 | 11,776 | 12,288 |
| `kimi-k3.1-pro` | `per_role` | 3, 5 | 11,776 | 12,544 |

Reading:

- On Hunyuan the `single` layout reads almost nothing, although the text of each request starts with the whole text of the request before it. `hy4` reads about 700 tokens on every request, the first one included.
- On Hunyuan the `per_role` layout reads the prefix that the previous request sent.
- DeepSeek and Kimi read the same prefix in both layouts.
- In these replays every model answered with real `tool_use` blocks in both layouts, and no answer copied the `<|role|>` or `<tool_call>` markup of the transcript. A longer look at `hy4` found a fault. See [Malformed tool calls on `hy4`](#malformed-tool-calls-on-hy4).

Two control sessions sent to Hunyuan without Roundhouse agree with this. Three turns as alternating user and assistant messages read 11,264 tokens (`hy4-flash`) and 11,072 tokens (`hy4`) on turns 2 and 3. The same document in the `system` field, with one growing user message, read 0 on every turn.

### Live runs of the task

Each row is one run of the workload. The token counts are sums over the requests of the run, as the provider reported them. Every run fixed the bug. The `single` rows are from 2026-11-28 and the other rows from 2026-11-29. A direct run is Claude Code against TokenHub with no Roundhouse. A refused tool call is one that the client answered with an input validation error, because the input did not fit the schema of the tool.

| Model | Path | Requests | Input tokens not from cache | Cache-read tokens | Output tokens | Cached share of input | Refused tool calls |
|---|---|---|---|---|---|---|---|
| `hy4-flash` | Roundhouse, `single` | 3 | 39,071 | 768 | 822 | 1.9% | 0 |
| `hy4-flash` | Roundhouse, `per_role` | 5 | 14,589 | 52,608 | 602 | 78.3% | 0 |
| `hy4-flash` | Roundhouse, `tool_blocks` | 3 | 13,943 | 25,600 | 566 | 64.7% | 0 |
| `hy4-flash` | Direct | 5 | 13,842 | 52,224 | 755 | 79.0% | 0 |
| `hy4` | Roundhouse, `single` | 3 | 38,713 | 1,216 | 2,432 | 3.0% | 0 |
| `hy4` | Roundhouse, `per_role` | 8 | 14,388 | 95,808 | 4,691 | 86.9% | 2 |
| `hy4` | Roundhouse, `tool_blocks`, run 1 | 3 | 14,016 | 25,728 | 2,342 | 64.7% | 0 |
| `hy4` | Roundhouse, `tool_blocks`, run 2 | 5 | 13,365 | 53,440 | 2,022 | 80.0% | 0 |
| `hy4` | Roundhouse, `tool_blocks`, run 3 | 3 | 13,249 | 26,432 | 2,816 | 66.6% | 0 |
| `hy4` | Direct | 3 | 13,936 | 26,816 | 2,499 | 65.8% | 0 |

Reading:

- On `per_role` and on `tool_blocks`, every request after the first read the prefix that the request before it sent.
- The cached share grows with the number of requests of a run, because each added request reads the whole prefix again. Compare the input tokens not from cache between rows, not the share.
- On `hy4-flash`, the runs on `per_role` and `tool_blocks` and the direct run paid for almost the same input.
- The `hy4` run on `per_role` needed 8 requests. Two of its tool calls were malformed, the client refused them, and the model had to call again. The next section measures that fault.
- The three `hy4` runs on `tool_blocks` needed 3, 5, and 3 requests, and the client refused no tool call. They paid for about the same input as the direct run.

### Malformed tool calls on `hy4`

In the `single` and `per_role` layouts Roundhouse sends an earlier tool call as text: `<tool_call id="..." name="...">{...}</tool_call>`. One request of the `hy4` run on `per_role` above, the one whose answer held the first malformed call, was sent again many times in four layouts:

- `per_role`, as recorded: 5 messages.
- `single`: the same blocks in one user message.
- Tool blocks: as recorded, but each earlier tool call is a `tool_use` block and each tool result is a `tool_result` block. Every other block is unchanged. This is the body of the `tool_blocks` layout. The replay script built it.
- Full structure: a `system` field, text without the `<|role|>` tags, and real `tool_use` and `tool_result` blocks. Roundhouse cannot send this layout. The replay script built it.

Each request was streamed with the default sampling of the provider. A tool call counts as malformed when its input is not a JSON object, lacks a key that the tool schema requires, holds a key that the schema does not name, or names a tool that the request does not offer.

| Model | Layout | Answers | Answers with a malformed tool call |
|---|---|---|---|
| `hy4` | `per_role` | 30 | 24 |
| `hy4` | `single` | 30 | 15 |
| `hy4` | Tool blocks | 30 | 0 |
| `hy4` | Full structure | 30 | 0 |
| `hy4-flash` | `per_role` | 10 | 0 |
| `hy4-flash` | `single` | 10 | 0 |
| `hy4-flash` | Tool blocks | 10 | 0 |
| `hy4-flash` | Full structure | 10 | 0 |

The malformed calls were of four kinds: a `Write` call without its `file_path`, input that held markup of the provider's own tool-call format (`<arg_key:...>`, `</arg_value:...>`), input that was not JSON, and a tool name that was text of the transcript, such as a call id.

Reading:

- On `hy4`, the text form of earlier tool calls is enough to break the next tool call. It broke half of the answers on `single`, the default layout.
- `per_role` made the fault more frequent on `hy4`: 24 of 30 answers against 15 of 30. The chance of a difference this large with no real effect is about 3% (Fisher's exact test).
- Real tool blocks removed the fault, with the rest of the structure or without it. So the cause is the text form of the earlier tool calls. It is not the `<|role|>` tags and not the place of the system text.
- With tool blocks the request still read the cache: 13,184 tokens from the second replay on, against 13,376 on `per_role`.
- `hy4-flash` showed no fault in any layout.

A second request of the same run, the one whose answer held the second malformed call, gave 1 malformed call in 10 answers on `per_role`. It was not sent in the other layouts.

After `tool_blocks` was built, one request that Roundhouse sent on it was sent again 30 times on `hy4`: the third request of run 2 in the table above, with three earlier tool calls in it. No answer held a malformed tool call. The answers held 31 tool calls, all of them `Edit`, the tool whose calls were malformed on `per_role`.

### What these runs do not prove

- There is one task, and one run for each row of the live table. The number of requests in a run changes from run to run.
- The fault rates are for one or two points of one conversation. No rate over a whole task or a set of tasks was measured.
- Whether `per_role` lowers or raises the cost of a solved task on `hy4` is not measured. It saves input tokens and adds requests.
- The three `hy4` runs on `tool_blocks` hold 8 requests with earlier tool calls in them, all on one task. That is too few to give a fault rate for `tool_blocks`.
- The cache rule of Hunyuan is inferred from these runs. It was not read from a provider document.
- One of three `per_role` replays on `kimi-k3.1-pro` read 256 tokens on request 3. The other two read 12,544.
- Nothing here was run against Anthropic's own endpoint.

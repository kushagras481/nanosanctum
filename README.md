# NanoSanctum

**Four tool-using agents share one 3B model and one KV cache on an 8 GB Jetson, in under 7 GB.**

NanoSanctum is a C++20 serving layer on llama.cpp's `libllama`. llama.cpp runs the model.
NanoSanctum decides which requests run, how much of the key-value (KV) cache each one may use,
and which cached prompts they share.

Against `llama-server` from the same llama.cpp commit, on a Jetson Orin Nano Super:

- **Real agents wait 30.9% less for their first token:** a mean time to first token (TTFT) of
  299.8 ms against 433.5 ms, with a lead on all six task sets.
- **First requests wait 40.6% less** (1,190 ms against 2,005 ms). The agents start together
  and share one copy of their system prompt instead of each computing it.
- **Later requests are even.** The 20.3 ms gap is smaller than the 25.1 ms `llama-server` loses
  by returning token IDs (see Setup).
- **Under memory pressure, no request fails.** In a tuning run with 4,096 KV cells, NanoSanctum
  finished all 96 requests at 3.1 s mean TTFT. `llama-server` with four slots finished none.
  With one slot it finished all 96, at 8.7 s.

![Live dashboard: four agents on one ns_server on the Jetson](demo/jetson.svg)

A live recording from the Jetson, played back in real time. It's a demo, not a benchmark. Once
the first agent's system prompt is cached, the other three switch to it: `joined` counts the
prompt tokens they skip, `deduped` the duplicate cells they free, and `shared` the cells saved
by reading one stored copy.

## The problem

Each agent turn resends the whole conversation, and agents built from one template start with
the same system prompt. `llama-server` has two problems with this traffic:

- **It computes a shared prompt once per agent.** Four agents that start together each compute
  the same system prompt at the same time.
- **It starts requests without checking they fit.** It runs a request whenever a slot is free.
  If the KV cache fills up mid-request, every running request fails with "Context size has
  been exceeded" (HTTP 500). The safe setting is fewer slots, so the largest requests always
  fit together, and requests queue for a slot.

NanoSanctum treats the KV cache as one budget. It shares cached prompts between requests and
starts a request only once every cell it needs is reserved.

## How it works

The KV cache stores attention keys and values for every token in use, one token per cell.

### The life of a request

1. **Match.** Find the longest start of the prompt that's already cached, using a radix tree
   (a compressed prefix tree) over token IDs.
2. **Reserve.** Claim every cell the rest of the prompt and the full reply need. If they don't
   fit, evict cached prompts no request is using, least recently used first, but only if that
   frees enough. Otherwise wait.
3. **Prefill in chunks.** Prefill computes the prompt's keys and values. Each step generates one
   token for every running request, then fills the rest of the batch with prompt chunks,
   oldest request first. While any request is generating, prompts get at most 256 tokens a step.
4. **Join.** If another request caches a matching prefix while this one is still in prefill,
   switch to it: free the duplicate cells and skip ahead.
5. **Publish.** Cache the prompt when prefill ends and the whole turn when the reply ends. Then
   release the reservation.

### Example: four agents start at once

Each agent's prompt is 1,152 tokens: a shared 1,024-token system prompt and 128 of its own.
Batches hold 512 tokens.

| Batch | Work |
|---|---|
| 1 | Agent A, prompt tokens 1–512 |
| 2 | Agent A, prompt tokens 513–1,024 |
| 3 | Agent A, its last 128 tokens. Agent B, its first 384 |

A's prompt is now cached, including the 1,024 shared tokens. B frees its 384 duplicate cells
and skips the next 640. C and D skip all 1,024. That's 2,688 prompt tokens never computed and
384 cells freed, which the engine reports as `skip` 2688 and `dedup` 384.

### Design choices

- **Reserve the whole reply up front.** A running request can't run out of cells, so no request
  is paused and recomputed. The cost: cells sit unused when a reply ends early, so fewer
  requests fit at once.
- **Count shared cells once.** Requests reading the same cached prompt are charged for it once,
  so sharing saves memory as well as compute.
- **First in, first out.** If the oldest waiting request doesn't fit, the ones behind it wait
  too, so smaller requests can't starve a large one. The cost: one large request at the front
  can hold up smaller ones that would fit.
- **Evict only when it makes a request fit.** Otherwise the cache would lose prompts and the
  request would still wait.

### The server

`ns_server` is an OpenAI-style HTTP server: `/v1/chat/completions` and `/v1/completions`, with
streaming, token IDs and cached-token counts. `GET /stats` reports the scheduler's live state.
One thread owns the engine. HTTP threads hand it requests and read tokens back.

## Results

### Setup

- **Hardware and model:** a Jetson Orin Nano Super 8 GB at its highest power mode (MAXN_SUPER).
  Llama 3.2 3B Instruct, 4-bit quantized (Q4_K_M). llama.cpp `918fe468`. Greedy decoding, which
  always picks the most likely token.
- **Memory rule:** every run must keep whole-system memory use (`MemTotal - MemAvailable`) at
  or under 7,000,000,000 bytes, with nothing swapped out.
- **Metric:** TTFT, measured by the client from sending a request to receiving its first
  generated token.
- **Baseline:** `llama-server` from the same commit, with one KV cache shared by all slots
  (`-kvu`) and the same memory flags (`-ub 512 -lm dio -ot 'token_embd\.weight=CUDA0'`). It ran
  two ways: reusing each slot's own previous prompt (`-cram 0`, "slot cache") and with its
  host-RAM prompt cache ("RAM cache"). The better of the two is the baseline.
- **Fairness:** each batch's cases, rules and baseline were fixed before its results came in.
  `llama-server` returns token IDs only with `verbose: true`, which adds up to 25.1 ms to its
  mean TTFT. Leads smaller than this handicap don't count.

### Real agents

Four agents with four tools (`list_files`, `read_file`, `search`, `run_tests`) answer questions
about a 223-line Python expense tracker, three tasks each, over six task sets. Each set was
recorded live on `ns_server`, then replayed token for token against every setup: 168 requests
per setup, with identical prompts and reply lengths.

TTFT in ms. Tokens/s counts generated tokens across all four agents.

| Setup | Mean TTFT | Median | 95th pct. | First requests | Later requests | Tokens/s |
|---|---|---|---|---|---|---|
| `ns_server` | **299.8** | 124 | 1,219 | **1,190.0** | 151.4 | 54.7 |
| `ns_server`, `join()` off | 407.9 | 118 | 2,197 | 1,955.4 | 150.0 | 49.3 |
| `llama-server`, RAM cache | 433.5 | 140 | 2,332 | 2,004.5 | 171.7 | 48.0 |
| `llama-server`, slot cache | 435.6 | 125 | 2,298 | 2,111.4 | 156.4 | 48.9 |
| `ns_server`, no caching | 1,367.6 | 1,163 | 2,555 | 1,988.4 | 1,264.1 | 22.2 |
| `llama-server`, no caching | 1,450.1 | 1,202 | 2,733 | 2,072.7 | 1,346.3 | 22.1 |

- **The lead comes from `join()`.** The agents share a 579-token system prompt. With `join()`
  off, first requests take 1,955.4 ms against `llama-server`'s 2,004.5, and the overall lead
  drops from 133.7 ms to 25.6 ms, 0.5 ms over the handicap.
- **Whole requests finish sooner:** mean total time per request is 15.1% lower, and throughput
  is 13.9% higher.
- **Later requests are 20.3 ms lower,** inside the handicap, so they don't count.
- **Memory doesn't separate them here.** At 16,384 cells, every setup peaked between 4,921 and
  5,576 MiB of whole-system memory, and none swapped.
- **The replay tracks the live runs,** which averaged 311.9 ms (first requests 1,235.4, later
  157.9).

### Synthetic multi-turn workloads

Four agents, eight turns each, over HTTP. A shared 1,024-token system prompt, user messages of
64–192 tokens, replies of 32–96 tokens and a pause of 0–1,000 ms before each later turn. Five
seeds that weren't used for tuning, 160 requests per setup.

| Setup | Mean TTFT | Median | 95th pct. | First turns | Later turns | Tokens/s |
|---|---|---|---|---|---|---|
| `ns_server` | **490.1** | 279 | 2,083 | **2,046.3** | 267.8 | 59.2 |
| `llama-server`, slot cache | 712.2 | 306 | 4,160 | 3,704.7 | 284.7 | 52.0 |
| `ns_server`, `join()` off | 734.1 | 272 | 4,681 | 3,922.2 | 278.7 | 53.4 |
| `llama-server`, RAM cache | 793.2 | 357 | 4,217 | 3,645.6 | 385.8 | 50.4 |
| `ns_server`, no caching | 3,798.1 | 3,188 | 7,266 | 3,622.1 | 3,823.2 | 20.3 |
| `llama-server`, no caching | 3,849.9 | 3,311 | 6,988 | 3,737.6 | 3,866.0 | 20.4 |

Mean TTFT is 31.2% lower than `llama-server`'s, with a lead on every seed. First turns are
44.8% lower. Later turns are 16.9 ms lower, inside the handicap.

**One workload goes the other way.** With no pauses and identical lengths, later turns take
461.1 ms, against 314.7 and 358.3 for the two `llama-server` setups. With `join()` off they
take 287.6 ms. The cause isn't proven. One explanation: `join()` finishes the agents' first
turns together, so their later requests arrive together and queue.

### Under memory pressure

The synthetic workload with smaller KV caches, on the three seeds used for tuning, one run
each. That makes this a tuning result, not a final comparison. NanoSanctum ran in-process
(`ns_bench`), so its TTFT skips the HTTP cost `llama-server` pays (4.7 ms with one agent).

| KV cells | NanoSanctum mean TTFT | Best `llama-server` that finished every request | `llama-server`, four slots: requests finished |
|---|---|---|---|
| 16,384 | **476.6 ms** | 712.3 ms (4 slots) | 96 of 96 |
| 8,192 | **479.4 ms** | 1,983.7 ms (3 slots) | 55–56 of 96 |
| 6,144 | **678.8 ms** | 4,200.4 ms (2 slots) | 25–26 of 96 |
| 4,096 | **3,084.0 ms** | 8,714.8 ms (1 slot) | 0 of 96 |

- **NanoSanctum finished every request at every size.** At 6,144 and 4,096 cells, 7 and 49
  requests waited for memory instead of failing (longest waits 3.1 and 9.3 s), and cached
  prompts were evicted to make room.
- **`llama-server` with four slots failed requests at 8,192 cells and below.** With fewer
  slots (`-np`) it finished every request, at 1,983.7–8,714.8 ms mean TTFT. Each slot count
  was set so that many copies of the largest request fit in the cache at once. Counts between
  that and four weren't tried.

![Live dashboard: the same agents with 2,048 KV cells](demo/jetson_2048.svg)

The same four agents recorded live with 2,048 KV cells, an eighth of the 16,384 used in the
benchmarks. Two first requests fit at the start, and the other two wait for cells (in amber).
When they start, the system prompt is already cached, so they reuse it from their first token
instead of joining partway (`joined` 147, against 1,306 at 16,384 cells). Later, cached prompts
are evicted, least recently used first. Every task finishes, with no swap.

## Limits

- **One device, one model, one run per task set or seed.** No claim of statistical
  significance.
- **Replays reserve exactly.** Benchmark replays send each reply's exact length as
  `max_tokens` and keep generating past the model's stop token. Live agents reserve the full
  `max_tokens` (192 here), which would make more requests wait under memory pressure. That
  wasn't measured.
- **63 of the 96 tool calls in the recordings failed:** bad arguments or made-up tools. The
  error went back to the agent. That's the 3B model's tool use, not serving.
- **Llama 3 chat format and greedy decoding only.**
- **Eviction frees cells, not process memory.** llama.cpp allocates the whole KV buffer at
  startup.
- **The radix-tree prefix cache isn't new.** SGLang's RadixAttention uses the same idea.
- **The benchmarks predate `/stats` and the dashboard.** They ran at `07b0f23` (memory
  pressure), `32c110f` (synthetic HTTP) and `97aca8d` (agents). The raw run files aren't in
  this repository.

## Build and run

```sh
git submodule update --init
scripts/fetch_model.sh
cmake -S . -B build
cmake --build build -j 6
ctest --test-dir build --output-on-failure
```

On a Mac, llama.cpp builds with Metal by default. On a Jetson, configure with CUDA instead:

```sh
cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 \
   -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
```

Tests labelled `model` need the model, and tests labelled `port` open local ports.

Start the server and talk to it:

```sh
build/ns_server models/Llama-3.2-3B-Instruct-Q4_K_M.gguf --ctx 16384 --slots 4
curl -s localhost:8080/v1/chat/completions \
   -d '{"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 32}'
curl -s localhost:8080/stats
```

Options: `--port N --ctx N --slots N --batch N --prefill N --hold N --jobs N --no-join`. With
`--limit-mb N --reserve-mb N`, the server sizes the KV cache at startup from memory use after
loading the model, and `--ctx` becomes the maximum. Requests must use temperature 0.

Run the agents, or record the dashboard:

```sh
python3 agents/agents.py --port 8080 --set 0 --out trace.jsonl
python3 demo/dash.py --model models/Llama-3.2-3B-Instruct-Q4_K_M.gguf --out runs/demo
python3 demo/render.py runs/demo/frames.jsonl demo.svg
```

`dash.py` starts its own `ns_server`, runs the four agents against it and redraws the dashboard
four times a second. `render.py` turns the recorded frames into an animated SVG.

## Code map

| Part | Files |
|---|---|
| KV ledger: reservations, shared cells counted once | `src/kv_ledger.*` |
| Radix-tree prefix cache, evicting least recently used leaves | `src/prefix_cache.*` |
| First-in, first-out scheduler with chunked prefill | `src/scheduler.*` |
| Engine on `libllama` | `src/engine.*` |
| Runner: the one thread that owns the engine | `src/runner.*`, `src/gen.h` |
| HTTP server, request parsing, reply formatting | `src/http.*`, `src/api.*`, `src/server.cpp` |
| Llama 3 chat format and token codec | `src/chat.*`, `src/codec.h` |
| In-process agent sessions with token histories | `src/agent.*` |
| Startup sizing from `/proc/meminfo` | `src/budget.*`, `src/startup.*` |
| In-process benchmark (`ns_bench`) | `src/bench.cpp` |
| Agents and their tools | `agents/` |
| Benchmark clients, workloads, trace replay | `bench/` |
| Live dashboard and SVG renderer | `demo/` |

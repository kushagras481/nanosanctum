# NanoSanctum

Several tool-using agents, one 3B model, one KV cache, under 7 GB.

NanoSanctum is a C++20 serving layer on `libllama` (llama.cpp). It runs four agents against one
Llama 3.2 3B model on a Jetson Orin Nano Super 8 GB, and every benchmark run is checked against
a 7 GB whole-system memory budget.
llama.cpp runs the model. NanoSanctum decides which requests run, which KV cells each one may
use, and which cached prefixes they share.

![Live dashboard: four agents on one ns_server on the Jetson](demo/jetson.svg)

Four agents working through task set 0 on the Jetson, recorded live from `GET /stats` and
played back in real time. This is a demo, not a measurement. All four agents send their first
requests at once. `join()` moves three of them onto the first agent's system prompt as soon as
it's cached (`joined`, `deduped`), and `shared` counts the cells that saves while they run.
Later requests mostly come from the cache.

## How it works

- **KV ledger** (`src/kv_ledger.*`). A request reserves every cell it will need before it starts:
  `prompt + max_tokens - 1`, minus the prefix it reuses. An admitted request can't run out of
  cells partway through, so nothing is ever preempted. Cells that several requests read are
  counted once.
- **Prefix cache** (`src/prefix_cache.*`). A radix tree over token IDs whose nodes hold finished
  prompts and chat turns in the KV cache. When a request doesn't fit, unused leaves are evicted
  least recently used first, but only if that makes it fit.
- **Scheduler** (`src/scheduler.*`). First in, first out. Each step decodes one token for every
  running request, then fills the rest of the batch with prompt chunks, oldest first (at most
  256 prompt tokens while anything is decoding). If the oldest waiting request doesn't fit, it
  and everything behind it wait for cells instead of failing.
- **`join()`**. A request partway through its prompt moves onto a prefix that another request
  has just published to the cache. It frees its duplicate cells and skips the rest of that
  prefix. This is how agents that start together share one system prompt.
- **`ns_server`** (`src/http.*`, `src/runner.*`). An OpenAI-style HTTP server:
  `/v1/chat/completions` and `/v1/completions` with streaming, token IDs and cached-token
  counts, plus `GET /stats` for live scheduler state. One thread owns the engine; HTTP threads
  hand it requests and read tokens back.

### One request

Match the longest cached prefix. Reserve the cells the rest of the prompt and the reply need,
or wait. Join the shared batch and prefill in chunks. When the prompt is done, publish it to the
cache; when the turn ends, publish the decoded history too and release the reservation.

Four agents starting together on 1152-token prompts (a shared 1024-token system prompt plus 128
of their own), with 512-token batches: the first two batches go to agent A. The third finishes
A with 128 tokens and starts B with 384. A's prompt is now cached, so B, C and D move onto its
1024 shared tokens. B frees its 384 duplicate cells and skips the other 640; C and D skip all
1024. The engine's counters show `skip` 2688 and `dedup` 384.

**Why reserve the whole reply up front?** So an admitted request never runs out of cells and
nothing has to be preempted or recomputed. The cost is reserved cells that go unused when a
reply ends early, and possibly fewer requests running at once.

## Results

All on one Jetson Orin Nano Super 8 GB (MAXN_SUPER), Llama 3.2 3B Instruct Q4_K_M, llama.cpp
`918fe468`, greedy decoding. TTFT is measured by the client, from sending a request to its
first generated token. The comparison is `llama-server` from the same llama.cpp commit with the
same memory flags (`-ub 512 -lm dio -ot 'token_embd\.weight=CUDA0'`), in two setups: per-slot
prefix reuse only (`-cram 0`, "slot cache") and with its host-RAM prompt cache ("RAM cache").
Each batch's cases, rules and baseline were fixed before its results came in, and the better
`llama-server` setup is the baseline.

To return token IDs, `llama-server` needs `verbose: true`, which was measured to cost it up to
25.1 ms of mean TTFT. A NanoSanctum lead smaller than that doesn't count as a lead.

### Real agents

Four Llama 3.2 3B agents with four tools (`list_files`, `read_file`, `search`, `run_tests`)
answer questions about a small Python project, three tasks each, over six task sets. Each set
was recorded live on `ns_server`, converted into an exact token-level workload, and replayed
against every case: 168 requests per case, with identical prompts and reply lengths.

| mean TTFT (ms) | all | p50 | p95 | first request | later requests | tok/s |
|---|---|---|---|---|---|---|
| `ns_server` | **299.8** | 124 | 1219 | **1190.0** | 151.4 | 54.7 |
| `ns_server`, `join()` off | 407.9 | 118 | 2197 | 1955.4 | 150.0 | 49.3 |
| `llama-server`, RAM cache | 433.5 | 140 | 2332 | 2004.5 | 171.7 | 48.0 |
| `llama-server`, slot cache | 435.6 | 125 | 2298 | 2111.4 | 156.4 | 48.9 |
| `ns_server`, no caching | 1367.6 | 1163 | 2555 | 1988.4 | 1264.1 | 22.2 |
| `llama-server`, no caching | 1450.1 | 1202 | 2733 | 2072.7 | 1346.3 | 22.1 |

- **30.9% lower mean TTFT than `llama-server`** (133.7 ms), with a lead in all six sets. First
  requests are 40.6% lower. Mean total time per request is 15.1% lower and throughput 13.9%
  higher.
- **Later requests are even:** 20.3 ms lower, inside the 25.1 ms handicap.
- **The lead is `join()`.** The agents share a 579-token system prompt and send their first
  requests together. Without `join()`, first requests take about as long as `llama-server`'s,
  and the overall lead shrinks to 25.6 ms, just over the handicap.
- **Memory isn't the difference here:** at 16,384 cells every case peaked at 4,921–5,576 MiB
  of whole-system memory and none swapped.
- The replay matches the live agents: the live recordings averaged 311.9 ms (first requests
  1235.4, later 157.9).

### Synthetic multi-turn workloads over HTTP

Four agents, eight turns, a shared 1024-token system prompt, user messages of 64–192 tokens,
replies of 32–96 and a 0–1000 ms pause before each later turn. Five new seeds, 160 requests
per case.

| mean TTFT (ms) | all | p50 | p95 | first turn | later turns | tok/s |
|---|---|---|---|---|---|---|
| `ns_server` | **490.1** | 279 | 2083 | **2046.3** | 267.8 | 59.2 |
| `ns_server`, `join()` off | 734.1 | 272 | 4681 | 3922.2 | 278.7 | 53.4 |
| `llama-server`, slot cache | 712.2 | 306 | 4160 | 3704.7 | 284.7 | 52.0 |
| `llama-server`, RAM cache | 793.2 | 357 | 4217 | 3645.6 | 385.8 | 50.4 |
| `ns_server`, no caching | 3798.1 | 3188 | 7266 | 3622.1 | 3823.2 | 20.3 |
| `llama-server`, no caching | 3849.9 | 3311 | 6988 | 3737.6 | 3866.0 | 20.4 |

31.2% lower mean TTFT than `llama-server` (a lead on every seed) and 44.8% lower on first turns.
Later turns are inside the handicap. **On a fixed workload with no pauses and identical lengths,
later turns are slower** than both `llama-server` setups (461.1 ms against 314.7 and 358.3).
Turning `join()` off brings them to 287.6 ms. The likely cause is that `join()` finishes the
agents' first turns almost together, so their later requests arrive together and queue. That
isn't proven.

### Under memory pressure

The same kind of workload at smaller KV caches, on three tuning seeds (one run each, so this
isn't a final comparison). NanoSanctum ran in-process here (`ns_bench`), so unlike `llama-server` its TTFT
has no HTTP cost (4.7 ms measured with one agent).

| KV cells | NanoSanctum mean TTFT | best complete `llama-server` | `llama-server -np 4`: requests finished |
|---|---|---|---|
| 16,384 | **476.6 ms** | 712.3 ms (`-np 4`) | 96 of 96 |
| 8,192 | **479.4 ms** | 1983.7 ms (`-np 3`) | 55–56 of 96 |
| 6,144 | **678.8 ms** | 4200.4 ms (`-np 2`) | 25–26 of 96 |
| 4,096 | **3084.0 ms** | 8714.8 ms (`-np 1`) | 0 of 96 |

NanoSanctum finished every request at every size. At 6,144 and 4,096 cells, requests waited for
memory instead of failing (7 and 49 of them, longest waits 3.1 and 9.3 s) and cached prefixes
were evicted. `llama-server` with four slots failed requests at 8,192 cells and below. With
fewer slots it finished everything, but slowly. The `-np` values shown were sized so every slot
fits the largest request; values in between weren't tried.

![Live dashboard: the same agents with 2,048 KV cells](demo/jetson_2048.svg)

The same four agents recorded live with 2,048 KV cells, an eighth of the benchmark setting. This
is a demo, not a measurement. At the start, two first requests fit and the other two wait for
cells (in amber). Once the system prompt is cached they start on it, so they reuse it instead of
joining partway through (`joined` 147, against 1,306 at 16,384 cells). Later, cached prefixes
are evicted, least recently used first, to make room. Every task still finishes, with no swap.

## Limits

- One device, one model, mostly one run per workload. No claim of statistical significance.
- Benchmark replays send each reply's exact length as `max_tokens` and ignore end-of-sequence,
  so reservations are exact. Live agents reserve `max_tokens` (192 here), which would make
  more requests wait under memory pressure. That wasn't measured.
- The 3B model is weak at tool use: 63 of the 96 tool calls in the recordings failed (bad
  arguments or made-up tools), and the error went back to the agent. That's agent quality, not
  serving.
- Llama 3 chat format and greedy decoding only.
- llama.cpp allocates the whole KV buffer at startup, so eviction frees cells for other
  requests, not process memory.
- A radix-tree prefix cache isn't new: SGLang's RadixAttention is the best-known example.
- The benchmarks ran before `/stats` and the dashboard were added: the memory-pressure batch at
  `07b0f23`, the synthetic HTTP batch at `32c110f` and the agents at `97aca8d`. The raw run
  files aren't in this repository.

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

```sh
build/ns_server models/Llama-3.2-3B-Instruct-Q4_K_M.gguf --ctx 16384 --slots 4
curl -s localhost:8080/v1/chat/completions \
   -d '{"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 32}'
curl -s localhost:8080/stats
```

Options: `--port N --ctx N --slots N --batch N --prefill N --hold N --jobs N --no-join`. With
`--limit-mb N --reserve-mb N`, the KV cache is sized at startup from memory use after loading
the model, and `--ctx` becomes the maximum. Requests must use temperature 0.

The agents and the dashboard:

```sh
python3 agents/agents.py --port 8080 --set 0 --out trace.jsonl
python3 demo/dash.py --model models/Llama-3.2-3B-Instruct-Q4_K_M.gguf --out runs/demo
python3 demo/render.py runs/demo/frames.jsonl demo.svg
```

`dash.py` starts its own `ns_server`, runs the four agents against it, and redraws the
dashboard four times a second. `render.py` turns the recorded frames into an animated SVG.

## Layout

| Part | Files |
|---|---|
| KV ledger: reservations, shared cells counted once | `src/kv_ledger.*` |
| Radix-tree prefix cache with LRU leaf eviction | `src/prefix_cache.*` |
| FIFO scheduler, reservations, chunked prompts | `src/scheduler.*` |
| Engine on `libllama` | `src/engine.*` |
| Runner: the one thread that owns the engine | `src/runner.*`, `src/gen.h` |
| HTTP server, request parsing, reply formatting | `src/http.*`, `src/api.*`, `src/server.cpp` |
| Llama 3 chat format and token codec | `src/chat.*`, `src/codec.h` |
| In-process agent sessions with token histories | `src/agent.*` |
| Startup sizing from `/proc/meminfo` | `src/budget.*`, `src/startup.*` |
| Agents and their tools | `agents/` |
| In-process benchmark (`ns_bench`) | `src/bench.cpp` |
| Benchmark clients, workloads, trace replay | `bench/` |
| Live dashboard and SVG renderer | `demo/` |

# NanoSanctum

**Four tool-using agents share one 3B model and one KV cache on an 8 GB Jetson, in under 7 GB.**

NanoSanctum is a C++20 serving layer on llama.cpp's `libllama`. llama.cpp runs the model.
NanoSanctum decides which requests run, which KV cells each one may use, and which cached
prompts they share.

Against `llama-server` from the same llama.cpp commit, on a Jetson Orin Nano Super:

- **Real agents wait 30.9% less for their first token** on average (299.8 ms against
  433.5 ms), with a lead on all six task sets.
- **The biggest gain is when agents start together.** First requests wait 40.6% less
  (1,190 ms against 2,005 ms), because the agents share one system prompt instead of each
  computing it.
- **Later requests are about even.** Both servers already reuse each agent's own history.
- **When memory is short, nothing fails.** In a tuning run with 4,096 KV cells, NanoSanctum
  finished all 96 requests at 3.1 s mean time to first token. `llama-server` with four
  slots finished none. With one slot it finished all 96, at 8.7 s.

![Live dashboard: four agents on one ns_server on the Jetson](demo/jetson.svg)

A live recording from the Jetson, played back in real time. It's a demo, not a benchmark. The
four agents start at once. As soon as the first agent's system prompt is cached, the other
three move onto it (`joined`, `deduped`), and `shared` counts the KV cells that saves. After
that, most of each request comes from the cache.

## The problem

An 8 GB board holds one 3B model and a modest KV cache. Agents are hard on that cache. Every
turn resends the whole conversation, and agents built from the same template start with the
same system prompt. `llama-server` handles this in two costly ways.

- **It computes a shared prompt once per agent.** Four agents that start together each prefill
  the same system prompt at the same time.
- **It starts requests without checking they fit.** It runs a request whenever a slot is
  free. If the cache runs out partway through, every running request fails with
  "Context size has been exceeded" (HTTP 500). The safe setting is fewer slots, so the
  largest requests always fit together, and then requests queue behind each other.

NanoSanctum treats the KV cache as one budget. It shares what it can and admits a request only
when the request is sure to finish.

## How it works

### The life of a request

1. **Match.** Find the longest prefix of the prompt already in the cache, using a radix tree
   over token IDs.
2. **Reserve.** Claim every cell the rest of the prompt and the full reply will need. If they
   don't fit, evict cached prefixes nobody is using, least recently used first, but only if
   that frees enough. Otherwise wait.
3. **Prefill in chunks.** Each step decodes one token for every running request, then fills
   the rest of the batch with prompt chunks, oldest request first. While anything is decoding,
   prompts get at most 256 tokens per step.
4. **Join.** If another request publishes a matching prefix while this one is still
   prefilling, move onto it: free the duplicate cells and skip ahead.
5. **Publish.** Cache the prompt when prefill finishes and the whole turn when the reply ends.
   Then release the reservation.

### Example: four agents start at once

Each agent's prompt is 1,152 tokens: a shared 1,024-token system prompt and 128 of its own.
Batches hold 512 tokens.

| Batch | Work |
|---|---|
| 1 | Agent A, prompt tokens 1–512 |
| 2 | Agent A, prompt tokens 513–1,024 |
| 3 | Agent A, its last 128 tokens. Agent B, its first 384 |

A's prompt is now cached, including the 1,024 shared tokens. B frees its 384 duplicate cells
and skips the next 640. C and D skip all 1,024. In total, 2,688 prompt tokens are never
computed and 384 cells are handed back. The engine's counters read `skip` 2688 and `dedup` 384.

### Design choices

- **Reserve the whole reply up front.** An admitted request can never run out of cells, so
  nothing is preempted or recomputed. The cost: cells sit unused when a reply ends early, and
  fewer requests may run at once.
- **Count shared cells once.** Requests that read the same cached prefix pay for it once. This
  is what makes sharing free up memory rather than just compute.
- **First in, first out.** If the oldest waiting request doesn't fit, everything behind it
  waits too. A large request can't be starved by smaller ones that keep fitting. The cost is
  head-of-line blocking.
- **Evict only when it makes a request fit.** Otherwise the cache would lose prefixes and the
  request would still wait.

### The server

`ns_server` is an OpenAI-style HTTP server: `/v1/chat/completions` and `/v1/completions`, with
streaming, token IDs and cached-token counts. `GET /stats` reports the scheduler's live state.
One thread owns the engine. HTTP threads hand it requests and read tokens back.

## Results

### Setup

- **Hardware and model:** one Jetson Orin Nano Super 8 GB (MAXN_SUPER), Llama 3.2 3B Instruct
  Q4_K_M, llama.cpp `918fe468`, greedy decoding.
- **Memory rule:** every run must keep whole-system memory use (`MemTotal - MemAvailable`) at
  or under 7,000,000,000 bytes, with nothing swapped out.
- **Metric:** time to first token (TTFT), measured by the client from sending a request to
  receiving its first generated token.
- **Baseline:** `llama-server` from the same commit, with one KV cache shared by all slots
  (`-kvu`) and the same memory flags (`-ub 512 -lm dio -ot 'token_embd\.weight=CUDA0'`). It ran
  two ways: reusing each slot's own prefix (`-cram 0`, "slot cache") and with its host-RAM
  prompt cache ("RAM cache"). The better of the two is the baseline.
- **Fairness:** each batch's cases, rules and baseline were fixed before its results came in.
  `llama-server` returns token IDs only with `verbose: true`, which costs it up to 25.1 ms of
  mean TTFT. A lead smaller than that doesn't count.

### Real agents

Four agents with four tools (`list_files`, `read_file`, `search`, `run_tests`) answer questions
about a small Python project, three tasks each, over six task sets. Each set was recorded live
on `ns_server`, then replayed token for token against every setup: 168 requests per setup,
with identical prompts and reply lengths.

TTFT in ms. First and later requests are means.

| Setup | Mean TTFT | p50 | p95 | First requests | Later requests | tok/s |
|---|---|---|---|---|---|---|
| `ns_server` | **299.8** | 124 | 1,219 | **1,190.0** | 151.4 | 54.7 |
| `ns_server`, `join()` off | 407.9 | 118 | 2,197 | 1,955.4 | 150.0 | 49.3 |
| `llama-server`, RAM cache | 433.5 | 140 | 2,332 | 2,004.5 | 171.7 | 48.0 |
| `llama-server`, slot cache | 435.6 | 125 | 2,298 | 2,111.4 | 156.4 | 48.9 |
| `ns_server`, no caching | 1,367.6 | 1,163 | 2,555 | 1,988.4 | 1,264.1 | 22.2 |
| `llama-server`, no caching | 1,450.1 | 1,202 | 2,733 | 2,072.7 | 1,346.3 | 22.1 |

- **`join()` is the lead.** The agents share a 579-token system prompt. With `join()` off,
  first requests take about as long as `llama-server`'s, and the overall lead shrinks from
  133.7 ms to 25.6 ms, just over the 25.1 ms handicap.
- **Whole requests are faster too:** mean total time per request is 15.1% lower and throughput
  13.9% higher.
- **Later requests:** 20.3 ms lower, which is inside the handicap, so it doesn't count.
- **Memory isn't what separates them here.** At 16,384 cells, every setup peaked between 4,921
  and 5,576 MiB of whole-system memory, and none swapped.
- **The replay tracks the live runs.** The live recordings averaged 311.9 ms (first requests
  1,235.4, later 157.9).

### Synthetic multi-turn workloads

Four agents, eight turns each, over HTTP. A shared 1,024-token system prompt, user messages of
64–192 tokens, replies of 32–96 tokens and a pause of 0–1,000 ms before each later turn. Five
new seeds, 160 requests per setup.

| Setup | Mean TTFT | p50 | p95 | First turns | Later turns | tok/s |
|---|---|---|---|---|---|---|
| `ns_server` | **490.1** | 279 | 2,083 | **2,046.3** | 267.8 | 59.2 |
| `llama-server`, slot cache | 712.2 | 306 | 4,160 | 3,704.7 | 284.7 | 52.0 |
| `ns_server`, `join()` off | 734.1 | 272 | 4,681 | 3,922.2 | 278.7 | 53.4 |
| `llama-server`, RAM cache | 793.2 | 357 | 4,217 | 3,645.6 | 385.8 | 50.4 |
| `ns_server`, no caching | 3,798.1 | 3,188 | 7,266 | 3,622.1 | 3,823.2 | 20.3 |
| `llama-server`, no caching | 3,849.9 | 3,311 | 6,988 | 3,737.6 | 3,866.0 | 20.4 |

Mean TTFT is 31.2% lower than `llama-server`'s, with a lead on every seed, and first turns are
44.8% lower. Later turns are inside the handicap.

**One case goes the other way.** On a fixed workload with no pauses and identical lengths,
later turns are slower: 461.1 ms, against 314.7 and 358.3 for the two `llama-server` setups.
With `join()` off they drop to 287.6 ms. The likely cause is that `join()` finishes the
agents' first turns almost together, so their later requests also arrive together and queue.
That hasn't been proven.

### Under memory pressure

The same kind of workload with smaller KV caches. These ran on three tuning seeds, one run
each, so they aren't a final comparison. NanoSanctum ran in-process (`ns_bench`), so unlike
`llama-server` its TTFT has no HTTP cost (measured at 4.7 ms with one agent).

| KV cells | NanoSanctum mean TTFT | Best `llama-server` that finished everything | `llama-server -np 4`, requests finished |
|---|---|---|---|
| 16,384 | **476.6 ms** | 712.3 ms (`-np 4`) | 96 of 96 |
| 8,192 | **479.4 ms** | 1,983.7 ms (`-np 3`) | 55–56 of 96 |
| 6,144 | **678.8 ms** | 4,200.4 ms (`-np 2`) | 25–26 of 96 |
| 4,096 | **3,084.0 ms** | 8,714.8 ms (`-np 1`) | 0 of 96 |

- **NanoSanctum finished every request at every size.** At 6,144 and 4,096 cells, 7 and 49
  requests waited for memory instead of failing (longest waits 3.1 and 9.3 s), and cached
  prefixes were evicted to make room.
- **`llama-server` with four slots failed requests at 8,192 cells and below.** With fewer
  slots it finished everything, but slowly. Each `-np` value shown was sized so that many
  copies of the largest request fit in the cache at once. Slot counts between that and four
  weren't tried.

![Live dashboard: the same agents with 2,048 KV cells](demo/jetson_2048.svg)

The same four agents, recorded live with 2,048 KV cells, an eighth of the benchmark setting.
Again a demo, not a benchmark. Only two first requests fit at the start, so the other two wait
for cells (in amber). By the time they start, the system prompt is cached, so they reuse it
from the beginning instead of joining partway (`joined` 147, against 1,306 at 16,384 cells).
Later, cached prefixes are evicted, least recently used first, to make room. Every task still
finishes, with no swap.

## Limits

- **Narrow evidence.** One device, one model, and most workloads ran once. No claim of
  statistical significance.
- **Replays reserve exactly.** Benchmark replays send each reply's exact length as
  `max_tokens` and ignore end-of-sequence. Live agents reserve the full `max_tokens` (192
  here), which would make more requests wait under memory pressure. That wasn't measured.
- **The agents are weak.** The 3B model is poor at tool use: 63 of the 96 tool calls in the
  recordings failed (bad arguments or made-up tools), and the error went back to the agent.
  That's agent quality, not serving.
- **Llama 3 chat format and greedy decoding only.**
- **Eviction frees cells, not process memory.** llama.cpp allocates the whole KV buffer at
  startup.
- **The radix tree isn't new.** SGLang's RadixAttention is the best-known example.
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
| Radix-tree prefix cache with LRU leaf eviction | `src/prefix_cache.*` |
| FIFO scheduler with chunked prefill | `src/scheduler.*` |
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

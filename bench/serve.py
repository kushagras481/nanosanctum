import argparse
import http.client
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

HOST = "127.0.0.1"
TIMEOUT_S = 600
WARM = [100] * 64
COLS = [
   "agent",
   "turn",
   "n_prompt",
   "n_gen",
   "ttft_ms",
   "total_ms",
   "prompt_ms",
   "n_cached",
]


@dataclass
class workload:
   sys: list = field(default_factory=list)
   turns: list = field(default_factory=list)


def load(path):
   w = workload()
   with open(path) as f:
      for line in f:
         key, *vals = line.split()
         vals = [int(v) for v in vals]
         if key == "sys":
            w.sys = vals
         elif key == "agent" and vals[0] <= len(w.turns):
            agent, wait, n_gen, *msg = vals
            if wait < 0 or n_gen < 1:
               raise ValueError(f"bad turn for agent {agent}")
            if agent == len(w.turns):
               w.turns.append([])
            w.turns[agent].append((wait, n_gen, msg))
         else:
            raise ValueError(f"bad workload line: {key}")
   if not w.sys or not w.turns:
      raise ValueError("incomplete workload")
   return w


def post(port, toks, n_gen, reuse):
   data = json.dumps(
      {
         "prompt": toks,
         "n_predict": n_gen,
         "stream": False,
         "return_tokens": True,
         "cache_prompt": reuse,
         "ignore_eos": True,
         "samplers": ["top_k"],
         "top_k": 1,
         "response_fields": ["tokens", "tokens_evaluated", "truncated", "timings"],
      }
   )
   conn = http.client.HTTPConnection(HOST, port, timeout=TIMEOUT_S)
   try:
      conn.connect()
      beg = time.perf_counter()
      conn.request("POST", "/completion", data, {"Content-Type": "application/json"})
      res = conn.getresponse()
      raw = res.read()
      total = (time.perf_counter() - beg) * 1000
   finally:
      conn.close()
   if res.status != 200:
      raise RuntimeError(f"HTTP {res.status}: {raw[:300]!r}")
   out = json.loads(raw)
   if (
      len(out["tokens"]) != n_gen
      or out["tokens_evaluated"] != len(toks)
      or out["truncated"]
   ):
      raise RuntimeError(
         f"unexpected reply: {len(out['tokens'])} tokens, "
         f"{out['tokens_evaluated']}/{len(toks)} prompt tokens, "
         f"truncated={out['truncated']}"
      )
   return total, out


def run_agent(port, w, agent, reuse, gate):
   toks = list(w.sys)
   rows = []
   gate.wait()
   for turn, (wait, n_gen, msg) in enumerate(w.turns[agent]):
      toks += msg
      time.sleep(wait / 1000)
      total, out = post(port, toks, n_gen, reuse)
      t = out["timings"]
      rows.append(
         (
            agent,
            turn,
            len(toks),
            len(out["tokens"]),
            total - t["predicted_ms"],
            total,
            t["prompt_ms"],
            t["cache_n"],
         )
      )
      toks += out["tokens"]
   return rows


def run(port, w, reuse):
   post(port, WARM, 2, False)
   beg = []
   n = len(w.turns)
   gate = threading.Barrier(n, action=lambda: beg.append(time.perf_counter()))
   with ThreadPoolExecutor(n) as pool:
      jobs = [pool.submit(run_agent, port, w, i, reuse, gate) for i in range(n)]
      rows = [row for job in jobs for row in job.result()]
   wall = (time.perf_counter() - beg[0]) * 1000
   return rows, wall


def dump(rows, wall, out):
   print(",".join(COLS), file=out)
   for r in rows:
      print(*r[:4], *(f"{v:.3f}" for v in r[4:7]), r[7], sep=",", file=out)
   gaps = [r[4] - r[6] for r in rows]
   print(f"# wall_ms={wall:.3f}", file=out)
   print(f"# hit={sum(r[7] for r in rows)}", file=out)
   print(f"# mean_gap_ms={sum(gaps) / len(gaps):.3f}", file=out)
   print(f"# max_gap_ms={max(gaps):.3f}", file=out)


def main():
   p = argparse.ArgumentParser()
   p.add_argument("workload")
   p.add_argument("--port", type=int, required=True)
   p.add_argument("--no-reuse", action="store_true")
   p.add_argument("--out", type=argparse.FileType("w"), default="-")
   args = p.parse_args()
   rows, wall = run(args.port, load(args.workload), not args.no_reuse)
   dump(rows, wall, args.out)


if __name__ == "__main__":
   main()

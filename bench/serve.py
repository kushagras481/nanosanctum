import argparse
import http.client
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

HOST = "127.0.0.1"
TIMEOUT_S = 600
WAIT_S = 0.5
MAX_WAIT_S = 8.0
JITTER = 0.25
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
   "n_tries",
]


class server_error(RuntimeError):
   pass


LOST = (ConnectionError, TimeoutError, http.client.IncompleteRead)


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


def post(port, toks, n_gen, reuse, beg=None):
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
      if beg is None:
         beg = time.perf_counter()
      conn.request("POST", "/completion", data, {"Content-Type": "application/json"})
      res = conn.getresponse()
      raw = res.read()
      total = (time.perf_counter() - beg) * 1000
   finally:
      conn.close()
   if res.status >= 500:
      raise server_error(f"HTTP {res.status}: {raw[:300]!r}")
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


def delay(k, rng):
   return min(WAIT_S * 2**k, MAX_WAIT_S) * (1 - JITTER * rng.random())


def ask(port, toks, n_gen, reuse, retries, rng, on_err):
   if retries is None:
      return *post(port, toks, n_gen, reuse), 1
   first = time.perf_counter()
   beg = None
   for k in range(retries + 1):
      try:
         return *post(port, toks, n_gen, reuse, beg), k + 1
      except (server_error, *LOST) as e:
         on_err(k, e)
      if k < retries:
         time.sleep(delay(k, rng))
      beg = first
   return None


def run_agent(port, w, agent, reuse, gate, retries):
   toks = list(w.sys)
   rows = []
   errs = []
   rng = random.Random(agent)
   gate.wait()
   for turn, (wait, n_gen, msg) in enumerate(w.turns[agent]):

      def on_err(k, e):
         errs.append((turn, isinstance(e, LOST)))
         print(f"failed try: agent={agent} turn={turn} try={k + 1} {e!r}", file=sys.stderr,
               flush=True)

      toks += msg
      time.sleep(wait / 1000)
      res = ask(port, toks, n_gen, reuse, retries, rng, on_err)
      if res is None:
         break
      total, out, n_tries = res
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
            n_tries,
         )
      )
      toks += out["tokens"]
   return rows, errs


def run(port, w, reuse, retries):
   post(port, WARM, 2, False)
   beg = []
   n = len(w.turns)
   gate = threading.Barrier(n, action=lambda: beg.append(time.perf_counter()))
   with ThreadPoolExecutor(n) as pool:
      jobs = [pool.submit(run_agent, port, w, i, reuse, gate, retries) for i in range(n)]
      res = [job.result() for job in jobs]
   wall = (time.perf_counter() - beg[0]) * 1000
   rows = [row for rs, _ in res for row in rs]
   errs = [err for _, es in res for err in es]
   n_stopped = sum(len(rs) < len(w.turns[i]) for i, (rs, _) in enumerate(res))
   info = {
      "total": sum(map(len, w.turns)),
      "done": len(rows),
      "failed": n_stopped,
      "errors": len(errs),
      "lost": sum(lost for _, lost in errs),
   }
   if errs:
      info["min_err_turn"] = min(turn for turn, _ in errs)
   return rows, wall, info


def dump(rows, wall, info, out):
   print(",".join(COLS), file=out)
   for r in rows:
      print(*r[:4], *(f"{v:.3f}" for v in r[4:7]), *r[7:], sep=",", file=out)
   print(f"# wall_ms={wall:.3f}", file=out)
   for k, v in info.items():
      print(f"# {k}={v}", file=out)
   if not rows:
      return
   gaps = [r[4] - r[6] for r in rows]
   print(f"# hit={sum(r[7] for r in rows)}", file=out)
   print(f"# mean_gap_ms={sum(gaps) / len(gaps):.3f}", file=out)
   print(f"# max_gap_ms={max(gaps):.3f}", file=out)


def main():
   p = argparse.ArgumentParser()
   p.add_argument("workload")
   p.add_argument("--port", type=int, required=True)
   p.add_argument("--no-reuse", action="store_true")
   p.add_argument("--retries", type=int)
   p.add_argument("--out", type=argparse.FileType("w"), default="-")
   args = p.parse_args()
   if args.retries is not None and args.retries < 0:
      p.error("--retries must not be negative")
   rows, wall, info = run(args.port, load(args.workload), not args.no_reuse, args.retries)
   dump(rows, wall, info, args.out)


if __name__ == "__main__":
   main()

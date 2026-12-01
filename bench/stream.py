import argparse
import http.client
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from serve import HOST, LOST, TIMEOUT_S, WARM, delay, load, server_error

FILL = 100
COLS = [
   "agent",
   "turn",
   "n_prompt",
   "n_gen",
   "ttft_ms",
   "total_ms",
   "stall_ms",
   "n_cached",
   "n_tries",
   "n_miss",
   "late",
]


class cut_stream(ConnectionError):
   pass


@dataclass
class reply:
   toks: list
   ttft: float
   total: float
   stall: float
   n_cached: int
   n_miss: int
   late: bool


def make_body(api, toks, n_gen, reuse):
   req = {
      "prompt": toks,
      "max_tokens": n_gen,
      "stream": True,
      "stream_options": {"include_usage": True},
      "ignore_eos": True,
   }
   if api == "ns":
      return {**req, "return_token_ids": True}
   return {**req, "verbose": True, "samplers": ["top_k"], "top_k": 1, "cache_prompt": reuse}


def new_toks(api, msg, n_seen):
   if api == "ns":
      toks = [tok for c in msg["choices"] for tok in c["token_ids"]]
      return toks, n_seen + len(toks)
   v = msg["__verbose"]
   if v.get("truncated"):
      raise RuntimeError("the prompt was truncated")
   return v["tokens"], v["tokens_predicted"]


def parse(api, lines, n_prompt, n_gen, beg):
   toks = []
   times = []
   n_miss = 0
   late = False
   usage = why = end = None
   for t, raw in lines:
      if not raw.endswith(b"\n"):
         break
      line = raw.strip()
      if not line or line.startswith(b":"):
         continue
      if end is not None or not line.startswith(b"data: "):
         raise RuntimeError(f"unexpected line: {line[:300]!r}")
      if line == b"data: [DONE]":
         end = t
         continue
      msg = json.loads(line[6:])
      if "error" in msg:
         raise server_error(f"error in stream: {msg['error']}")
      new, n_now = new_toks(api, msg, len(toks))
      gap = n_now - len(toks) - len(new)
      if gap < 0:
         raise RuntimeError(f"token count is {n_now} after {len(toks) + len(new)} tokens")
      if n_now > len(toks):
         late |= gap > 0 and not times
         times.append(t)
      n_miss += gap
      toks += [FILL] * gap + new
      for c in msg["choices"]:
         if why is not None:
            raise RuntimeError("got a chunk after the finish reason")
         why = c["finish_reason"]
      usage = msg.get("usage")
   if end is None:
      raise cut_stream(f"stream ended early after {len(toks)} tokens")
   if why != "length" or usage is None or len(toks) != n_gen:
      raise RuntimeError(f"unexpected reply: {len(toks)}/{n_gen} tokens, reason={why}, "
                         f"usage={usage}")
   if usage["prompt_tokens"] != n_prompt or usage["completion_tokens"] != n_gen:
      raise RuntimeError(f"unexpected usage for {n_prompt} + {n_gen} tokens: {usage}")
   return reply(
      toks=toks,
      ttft=(times[0] - beg) * 1000,
      total=(end - beg) * 1000,
      stall=max((b - a for a, b in zip(times, times[1:])), default=0) * 1000,
      n_cached=usage["prompt_tokens_details"]["cached_tokens"],
      n_miss=n_miss,
      late=late,
   )


def post(port, api, toks, n_gen, reuse, beg=None):
   data = json.dumps(make_body(api, toks, n_gen, reuse))
   lines = []
   conn = http.client.HTTPConnection(HOST, port, timeout=TIMEOUT_S)
   try:
      conn.connect()
      if beg is None:
         beg = time.perf_counter()
      conn.request("POST", "/v1/completions", data, {"Content-Type": "application/json"})
      res = conn.getresponse()
      if res.status != 200:
         err = f"HTTP {res.status}: {res.read()[:300]!r}"
         raise server_error(err) if res.status >= 500 else RuntimeError(err)
      for line in res:
         lines.append((time.perf_counter(), line))
   finally:
      conn.close()
   return parse(api, lines, len(toks), n_gen, beg)


def ask(port, api, toks, n_gen, reuse, retries, rng, on_err):
   if retries is None:
      return post(port, api, toks, n_gen, reuse), 1
   first = time.perf_counter()
   beg = None
   for k in range(retries + 1):
      try:
         return post(port, api, toks, n_gen, reuse, beg), k + 1
      except (server_error, *LOST) as e:
         on_err(k, e)
      if k < retries:
         time.sleep(delay(k, rng))
      beg = first
   return None


def run_agent(port, api, w, agent, reuse, gate, retries):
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
      res = ask(port, api, toks, n_gen, reuse, retries, rng, on_err)
      if res is None:
         break
      r, n_tries = res
      rows.append((agent, turn, len(toks), len(r.toks), r.ttft, r.total, r.stall, r.n_cached,
                   n_tries, r.n_miss, int(r.late)))
      toks += r.toks
   return rows, errs


def run(port, api, w, reuse, retries):
   post(port, api, WARM, 2, False)
   beg = []
   n = len(w.turns)
   gate = threading.Barrier(n, action=lambda: beg.append(time.perf_counter()))
   with ThreadPoolExecutor(n) as pool:
      jobs = [pool.submit(run_agent, port, api, w, i, reuse, gate, retries) for i in range(n)]
      res = [job.result() for job in jobs]
   wall = (time.perf_counter() - beg[0]) * 1000
   rows = [row for rs, _ in res for row in rs]
   errs = [err for _, es in res for err in es]
   info = {
      "total": sum(map(len, w.turns)),
      "done": len(rows),
      "failed": sum(len(rs) < len(w.turns[i]) for i, (rs, _) in enumerate(res)),
      "errors": len(errs),
      "lost": sum(lost for _, lost in errs),
      "hit": sum(r[7] for r in rows),
      "missing": sum(r[9] for r in rows),
      "late": sum(r[10] for r in rows),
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


def main():
   p = argparse.ArgumentParser()
   p.add_argument("workload")
   p.add_argument("--port", type=int, required=True)
   p.add_argument("--api", choices=["ns", "llama"], required=True)
   p.add_argument("--no-reuse", action="store_true")
   p.add_argument("--retries", type=int)
   p.add_argument("--out", type=argparse.FileType("w"), default="-")
   a = p.parse_args()
   if a.retries is not None and a.retries < 0:
      p.error("--retries must not be negative")
   if a.no_reuse and a.api == "ns":
      p.error("--no-reuse only works with llama; start ns_server with --hold 0 instead")
   rows, wall, info = run(a.port, a.api, load(a.workload), not a.no_reuse, a.retries)
   dump(rows, wall, info, a.out)


if __name__ == "__main__":
   main()

import argparse
import http.client
import json
import sys
import threading
import time
from pathlib import Path

import tools

HERE = Path(__file__).resolve().parent
HOST = "127.0.0.1"
N_GEN = 192
N_CTX = 4096
PAD = 16
MAX_CALLS = 6
TIMEOUT_S = 600
WARM = [100] * 64
FORMAT = '{"name": function name, "parameters": dictionary of argument name and its value}'
RULES = ("You are a careful assistant working in a small Python project called ledger. Use "
         "the tools to look at the project before you answer, one call at a time. When you "
         "know the answer, reply in plain text without JSON, in at most three sentences.")
LOST = (OSError, http.client.HTTPException)


def sys_prompt():
   head = ("Environment: ipython\nCutting Knowledge Date: December 2023\n"
           "Today Date: 26 Jul 2024\n\n"
           "You have access to the following functions. To call a function, please respond "
           f"with JSON for a function call.Respond in the format {FORMAT}.Do not use "
           "variables.\n\n")
   return head + "".join(json.dumps(s, indent=4) + "\n\n" for s in tools.SPECS) + RULES


class bad_reply(RuntimeError):
   pass


def post(port, path, body):
   conn = http.client.HTTPConnection(HOST, port, timeout=TIMEOUT_S)
   conn.connect()
   send = time.perf_counter()
   conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
   res = conn.getresponse()
   if res.status != 200:
      err = res.read()[:300]
      conn.close()
      raise bad_reply(f"HTTP {res.status}: {err!r}")
   return conn, res, send


def warm(port):
   conn, res, _ = post(port, "/v1/completions",
                       {"prompt": WARM, "max_tokens": 2, "ignore_eos": True, "temperature": 0})
   res.read()
   conn.close()


def chat(port, msgs, beg):
   body = {"messages": msgs, "max_tokens": N_GEN, "temperature": 0, "stream": True,
           "stream_options": {"include_usage": True}, "return_token_ids": True}
   conn, res, send = post(port, "/v1/chat/completions", body)
   r = {"send": send - beg, "first": None, "end": None, "prompt": None, "reply": [],
        "text": "", "why": None, "usage": None}
   try:
      for raw in res:
         t = time.perf_counter() - beg
         line = raw.strip()
         if not line or line.startswith(b":"):
            continue
         if not line.startswith(b"data: ") or r["end"] is not None:
            raise bad_reply(f"unexpected line: {line[:300]!r}")
         if line == b"data: [DONE]":
            r["end"] = t
            continue
         msg = json.loads(line[6:])
         if "error" in msg:
            raise bad_reply(f"error in stream: {msg['error']}")
         if "prompt_token_ids" in msg:
            r["prompt"] = msg["prompt_token_ids"]
         for c in msg["choices"]:
            if r["why"] is not None:
               raise bad_reply("got a chunk after the finish reason")
            if c["token_ids"] and r["first"] is None:
               r["first"] = t
            r["reply"] += c["token_ids"]
            r["text"] += c["delta"].get("content") or ""
            r["why"] = c["finish_reason"]
         r["usage"] = msg.get("usage") or r["usage"]
   except (KeyError, TypeError, AttributeError) as e:
      raise bad_reply(f"malformed chunk: {e!r}") from None
   finally:
      conn.close()
   if None in (r["end"], r["prompt"], r["why"], r["usage"], r["first"]):
      raise bad_reply("the stream ended early")
   u = r["usage"]
   if u["prompt_tokens"] != len(r["prompt"]) or u["completion_tokens"] != len(r["reply"]):
      raise bad_reply(f"usage {u} doesn't match the token IDs")
   return r


def parse_call(txt):
   s = txt.strip()
   if not s.startswith("{"):
      return None
   try:
      j = json.loads(s)
   except json.JSONDecodeError as e:
      raise tools.tool_error(f"that isn't valid JSON ({e.msg}); call one function as "
                             f"{FORMAT}") from None
   if not isinstance(j, dict) or not isinstance(j.get("name"), str):
      raise tools.tool_error(f"a call must look like {FORMAT}")
   return j["name"], j.get("parameters", {})


class agent:
   def __init__(self, idx, tasks, port, log):
      self.idx = idx
      self.tasks = tasks
      self.port = port
      self.log = log
      self.msgs = [{"role": "system", "content": sys_prompt()}]
      self.n_last = 0
      self.n_new = len(self.msgs[0]["content"].encode())
      self.st = {"agent": idx, "requests": 0, "answered": 0, "limit": 0, "calls": 0,
                 "failed": 0, "stopped": None}

   def add(self, role, txt):
      self.msgs.append({"role": role, "content": txt})
      if role != "assistant":
         self.n_new += len(txt.encode())

   def run(self, gate, beg):
      gate.wait()
      for task, ask in enumerate(self.tasks):
         self.add("user", ask)
         if not self.task(task, beg[0]):
            return self.st
      return self.st

   def task(self, task, beg):
      for step in range(MAX_CALLS):
         need = self.n_last + self.n_new + PAD + N_GEN
         if need > N_CTX:
            self.st["stopped"] = f"context: task {task} step {step} needs {need}"
            return False
         rec = {"agent": self.idx, "task": task, "step": step}
         try:
            r = chat(self.port, self.msgs, beg)
         except (bad_reply, ValueError, *LOST) as e:
            self.log({**rec, "err": repr(e)})
            self.st["stopped"] = f"error: task {task} step {step}"
            return False
         self.st["requests"] += 1
         self.n_last = len(r["prompt"]) + len(r["reply"])
         self.n_new = 0
         rec.update(send=r["send"], first=r["first"], end=r["end"], prompt=r["prompt"],
                    reply=r["reply"], why=r["why"], text=r["text"],
                    n_cached=r["usage"]["prompt_tokens_details"]["cached_tokens"],
                    kind="answer", tool=None, ok=None, tool_ms=None, n_result=None)
         self.add("assistant", r["text"])
         try:
            call = parse_call(r["text"])
         except tools.tool_error as e:
            call = e
         if call is None:
            self.log(rec)
            self.st["answered"] += 1
            return True
         rec["kind"] = "call"
         if step == MAX_CALLS - 1:
            self.log(rec)
            self.st["limit"] += 1
            return True
         t = time.perf_counter()
         try:
            if isinstance(call, tools.tool_error):
               raise call
            rec["tool"] = call[0]
            out = {"output": tools.call(*call)}
         except tools.tool_error as e:
            out = {"error": str(e)}
         rec["tool_ms"] = (time.perf_counter() - t) * 1000
         rec["ok"] = "output" in out
         res = json.dumps(out)
         rec["n_result"] = len(res.encode())
         self.st["calls"] += 1
         self.st["failed"] += not rec["ok"]
         self.add("tool", res)
         self.log(rec)
      return True


def run(port, tasks, out):
   lock = threading.Lock()

   def log(rec):
      with lock:
         out.write(json.dumps(rec) + "\n")
         out.flush()

   warm(port)
   beg = []
   res = []
   gate = threading.Barrier(len(tasks), action=lambda: beg.append(time.perf_counter()))
   ags = [agent(i, ts, port, log) for i, ts in enumerate(tasks)]
   thrs = [threading.Thread(target=lambda a=a: res.append(a.run(gate, beg))) for a in ags]
   for t in thrs:
      t.start()
   for t in thrs:
      t.join()
   wall = time.perf_counter() - beg[0]
   if len(res) != len(ags):
      raise RuntimeError(f"{len(ags) - len(res)} agent threads crashed")
   return sorted(res, key=lambda s: s["agent"]), wall


def main():
   p = argparse.ArgumentParser()
   p.add_argument("--port", type=int, required=True)
   p.add_argument("--set", type=int, required=True)
   p.add_argument("--tasks", type=Path, default=HERE / "tasks.json")
   p.add_argument("--out", type=argparse.FileType("w"), required=True)
   a = p.parse_args()
   sets = json.loads(a.tasks.read_text())["sets"]
   if not 0 <= a.set < len(sets):
      p.error(f"--set must be from 0 to {len(sets) - 1}")
   stats, wall = run(a.port, sets[a.set], a.out)
   for s in stats:
      print(json.dumps(s))
   tot = {k: sum(s[k] for s in stats) for k in ("requests", "answered", "limit", "calls",
                                                "failed")}
   print(f"# wall_s={wall:.3f}")
   for k, v in tot.items():
      print(f"# {k}={v}")
   print(f"# stopped={sum(s['stopped'] is not None for s in stats)}")
   return 1 if any(s["stopped"] and s["stopped"].startswith("error") for s in stats) else 0


if __name__ == "__main__":
   sys.exit(main())

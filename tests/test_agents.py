import io
import json
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agents"))
import agents
import tools

EOT = 1000
CALL = '{"name": "list_files", "parameters": {"path": "tests"}}'
READ = '{"name": "read_file", "parameters": {"path": "README.md", "end": 1}}'
SCRIPT = {
   "t0a": [CALL, "  done a  "],
   "t0b": ["b"],
   "bad": ["{not json", '{"name": "rm", "parameters": {}}', '{"parameters": {}}', READ, "ok"],
   "loop": [CALL] * 6,
   "after": ["fine"],
   "boom": [],
   "cut": ["x" * 5],
   "caf\u00e9": ["b"],
}
GAP_S = 0.05


def render(msgs):
   return list("".join(f"<{m['role']}>{m['content']}" for m in msgs).encode()) + [EOT + 1]


class fake(BaseHTTPRequestHandler):
   def log_message(self, *_):
      pass

   def do_POST(self):
      body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
      srv = self.server
      if self.path == "/v1/completions":
         srv.warm.append(body)
         return self.send(200, b'{"choices": []}', "application/json")
      msgs = body["messages"]
      with srv.lock:
         srv.got.append(body)
      i = max(k for k, m in enumerate(msgs) if m["role"] == "user")
      task = msgs[i]["content"]
      if task == "boom":
         return self.send(500, b'{"error": {"message": "no"}}', "application/json")
      txt = SCRIPT[task][sum(m["role"] == "assistant" for m in msgs[i:])]
      why = "length" if task == "cut" else "stop"
      self.send_response(200)
      self.send_header("Content-Type", "text/event-stream")
      self.end_headers()
      evs = self.sse(render(msgs), txt, why, srv.mangle)
      self.wfile.write(evs[0])
      self.wfile.flush()
      time.sleep(GAP_S)
      self.wfile.write(b"".join(evs[1:]))

   def sse(self, prompt, txt, why, mangle):
      pieces = [(t, chr(t)) for t in txt.encode()] + ([(EOT, "")] if why == "stop" else [])
      out = []
      for i, (tok, c) in enumerate(pieces):
         delta = {"role": "assistant", "content": c} if i == 0 else {"content": c}
         ch = {"choices": [{"index": 0, "delta": delta, "token_ids": [tok],
                            "finish_reason": None}]}
         if i == 0:
            ch["prompt_token_ids"] = prompt
         if mangle == "ids" and i == 1:
            del ch["choices"][0]["token_ids"]
         out.append(ch)
      out.append({"choices": [{"index": 0, "delta": {}, "token_ids": [],
                               "finish_reason": why}]})
      out.append({"choices": [], "usage": {
         "prompt_tokens": len(prompt), "completion_tokens": len(pieces) + (mangle == "usage"),
         "total_tokens": len(prompt) + len(pieces),
         "prompt_tokens_details": {"cached_tokens": 3}}})
      return [b"data: " + json.dumps(c).encode() + b"\n\n" for c in out] + [b"data: [DONE]\n\n"]

   def send(self, code, data, kind):
      self.send_response(code)
      self.send_header("Content-Type", kind)
      self.send_header("Content-Length", str(len(data)))
      self.end_headers()
      self.wfile.write(data)


class server:
   def __init__(self, mangle=None):
      self.srv = ThreadingHTTPServer(("127.0.0.1", 0), fake)
      self.srv.got = []
      self.srv.warm = []
      self.srv.lock = threading.Lock()
      self.srv.mangle = mangle
      self.thr = threading.Thread(target=self.srv.serve_forever, daemon=True)

   def __enter__(self):
      self.thr.start()
      return self.srv

   def __exit__(self, *_):
      self.srv.shutdown()
      self.srv.server_close()


def run(tasks, mangle=None):
   out = io.StringIO()
   with server(mangle) as srv:
      stats, wall = agents.run(srv.server_address[1], tasks, out)
   recs = [json.loads(x) for x in out.getvalue().splitlines()]
   return stats, recs, srv


def by(recs, agent):
   return sorted((r for r in recs if r["agent"] == agent), key=lambda r: (r["task"], r["step"]))


class test_parse(unittest.TestCase):
   def test_calls(self):
      self.assertIsNone(agents.parse_call("The answer is 4."))
      self.assertIsNone(agents.parse_call(""))
      self.assertEqual(agents.parse_call(' \n' + CALL + '\n'), ("list_files", {"path": "tests"}))
      self.assertEqual(agents.parse_call('{"name": "run_tests"}'), ("run_tests", {}))
      for bad in ["{x", '{"name": 3}', '{"parameters": {}}', CALL + CALL]:
         with self.assertRaises(tools.tool_error, msg=bad):
            agents.parse_call(bad)

   def test_sys(self):
      s = agents.sys_prompt()
      self.assertTrue(s.startswith("Environment: ipython\nCutting Knowledge Date: December 2023"
                                   "\nToday Date: 26 Jul 2024\n\nYou have access to the "
                                   "following functions. To call a function, please respond "
                                   "with JSON for a function call.Respond in the format "
                                   '{"name": function name, "parameters": dictionary of '
                                   "argument name and its value}.Do not use variables.\n\n{"))
      self.assertTrue(s.endswith("}\n\n" + agents.RULES))
      self.assertEqual(s.count('\n    "type": "function"'), len(tools.SPECS))


class test_run(unittest.TestCase):
   def test_flow(self):
      stats, recs, srv = run([["t0a", "t0b"], ["bad"], ["loop", "after"], ["boom", "t0b"]])
      self.assertEqual(len(srv.warm), 1)
      self.assertEqual([s["agent"] for s in stats], [0, 1, 2, 3])

      a0 = by(recs, 0)
      self.assertEqual([(r["task"], r["step"], r["kind"]) for r in a0],
                       [(0, 0, "call"), (0, 1, "answer"), (1, 0, "answer")])
      self.assertEqual(a0[0]["tool"], "list_files")
      self.assertTrue(a0[0]["ok"])
      self.assertEqual(a0[1]["reply"], list(b"  done a  ") + [EOT])
      self.assertEqual(a0[1]["text"], "  done a  ")
      self.assertEqual(a0[1]["why"], "stop")
      self.assertEqual(a0[1]["n_cached"], 3)
      for r in [r for r in recs if "err" not in r]:
         self.assertGreaterEqual(r["end"] - r["first"], GAP_S * 0.8)
         self.assertLess(r["send"], r["first"])
         self.assertLessEqual(r["first"], r["end"])
         self.assertEqual(r["prompt"][-1], EOT + 1)
      self.assertLess(a0[0]["end"], a0[1]["send"])
      self.assertEqual(stats[0], {"agent": 0, "requests": 3, "answered": 2, "limit": 0,
                                  "calls": 1, "failed": 0, "stopped": None})

      self.assertEqual(sum(b["messages"][-1]["content"] == "t0b" for b in srv.got), 1)
      last = [b for b in srv.got if b["messages"][-1]["content"] == "t0b"][0]
      roles = [m["role"] for m in last["messages"]]
      self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant", "user"])
      self.assertEqual(last["messages"][0]["content"], agents.sys_prompt())
      self.assertEqual(json.loads(last["messages"][3]["content"]),
                       {"output": "tests/test_budget.py\ntests/test_entry.py\n"
                                  "tests/test_money.py\ntests/test_report.py\n"
                                  "tests/test_store.py"})
      self.assertEqual(last["messages"][4]["content"], "  done a  ")
      self.assertEqual(a0[0]["n_result"], len(last["messages"][3]["content"].encode()))
      for b in srv.got:
         self.assertEqual({k: b[k] for k in b if k != "messages"},
                          {"max_tokens": 192, "temperature": 0, "stream": True,
                           "stream_options": {"include_usage": True},
                           "return_token_ids": True})

      a1 = by(recs, 1)
      self.assertEqual([(r["kind"], r["tool"], r["ok"]) for r in a1],
                       [("call", None, False), ("call", "rm", False), ("call", None, False),
                        ("call", "read_file", True), ("answer", None, None)])
      self.assertEqual(stats[1]["failed"], 3)
      self.assertEqual(stats[1]["calls"], 4)
      final = [b for b in srv.got if b["messages"][1]["content"] == "bad"][-1]["messages"]
      errs = [json.loads(m["content"]) for m in final if m["role"] == "tool"]
      self.assertIn("isn't valid JSON", errs[0]["error"])
      self.assertIn("there is no tool 'rm'", errs[1]["error"])
      self.assertIn("a call must look like", errs[2]["error"])
      self.assertEqual(errs[3], {"output": "1: # ledger"})

      a2 = by(recs, 2)
      self.assertEqual(len(a2), 7)
      self.assertEqual([r["step"] for r in a2[:6]], list(range(6)))
      self.assertTrue(all(r["kind"] == "call" for r in a2[:6]))
      self.assertIsNone(a2[5]["tool"])
      self.assertIsNone(a2[5]["tool_ms"])
      self.assertEqual((a2[6]["task"], a2[6]["kind"]), (1, "answer"))
      self.assertEqual(stats[2]["limit"], 1)
      self.assertEqual(stats[2]["calls"], 5)
      after = [b for b in srv.got if b["messages"][-1]["content"] == "after"][0]["messages"]
      self.assertEqual([m["role"] for m in after[-3:]], ["tool", "assistant", "user"])

      a3 = by(recs, 3)
      self.assertEqual(len(a3), 1)
      self.assertIn("HTTP 500", a3[0]["err"])
      self.assertEqual(stats[3]["stopped"], "error: task 0 step 0")
      self.assertEqual(stats[3]["requests"], 0)

   def test_length(self):
      stats, recs, _ = run([["cut"]])
      self.assertEqual(recs[0]["why"], "length")
      self.assertEqual(recs[0]["reply"], list(b"xxxxx"))
      self.assertEqual(stats[0]["answered"], 1)

   def test_context(self):
      with mock.patch.object(agents, "N_CTX", len(agents.sys_prompt()) + 3 + 16 + 192 + 30):
         stats, recs, srv = run([["t0a", "t0b"]])
      self.assertEqual(len(recs), 1)
      self.assertIn("context: task 0 step 1 needs", stats[0]["stopped"])
      self.assertEqual(len(srv.got), 1)
      need = len(recs[0]["prompt"]) + len(recs[0]["reply"]) + 16 + 192
      tool_msg = json.dumps({"output": tools.call("list_files", {"path": "tests"})})
      self.assertIn(f"needs {need + len(tool_msg.encode())}", stats[0]["stopped"])

   def test_edge(self):
      need = len(agents.sys_prompt()) + len("caf\u00e9".encode()) + 16 + 192
      with mock.patch.object(agents, "N_CTX", need):
         stats, recs, _ = run([["caf\u00e9"]])
      self.assertEqual(stats[0]["answered"], 1)
      with mock.patch.object(agents, "N_CTX", need - 1):
         stats, recs, srv = run([["caf\u00e9"]])
      self.assertEqual(stats[0]["stopped"], f"context: task 0 step 0 needs {need}")
      self.assertEqual((recs, srv.got), ([], []))

   def test_mangled(self):
      stats, recs, _ = run([["t0a"]], mangle="ids")
      self.assertIn("malformed chunk", recs[0]["err"])
      self.assertEqual(stats[0]["stopped"], "error: task 0 step 0")
      stats, recs, _ = run([["t0a"]], mangle="usage")
      self.assertIn("doesn't match the token IDs", recs[0]["err"])

   def test_crash(self):
      with mock.patch.object(tools, "call", side_effect=ZeroDivisionError), \
           mock.patch.object(threading, "excepthook", lambda *_: None):
         with self.assertRaisesRegex(RuntimeError, "1 agent threads crashed"):
            run([["t0a"], ["t0b"]])


if __name__ == "__main__":
   unittest.main()

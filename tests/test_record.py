import io
import json
import os
import stat
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import record
import run

FAKE = r'''#!/usr/bin/env python3
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODE = os.environ["FAKE_MODE"]
print(json.dumps(sys.argv[1:]), file=sys.stderr, flush=True)
if MODE == "die":
   sys.exit(3)


def sse(c):
   return b"data: " + json.dumps(c).encode() + b"\n\n"


class fake(BaseHTTPRequestHandler):
   def log_message(self, *_):
      pass

   def reply(self, code, data, kind):
      self.send_response(code)
      self.send_header("Content-Type", kind)
      self.send_header("Content-Length", str(len(data)))
      self.end_headers()
      self.wfile.write(data)

   def do_GET(self):
      self.reply(200, b"{}", "application/json")

   def do_POST(self):
      self.rfile.read(int(self.headers["Content-Length"]))
      if self.path == "/v1/completions":
         return self.reply(200, b"{}", "application/json")
      if MODE == "fail":
         return self.reply(500, b"{}", "application/json")
      if MODE == "hang":
         time.sleep(60)
      ch = [{"prompt_token_ids": [1, 2, 3], "choices": [{"index": 0, "delta": {
               "role": "assistant", "content": "done"}, "token_ids": [5],
               "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "token_ids": [128009],
                          "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2,
                                      "total_tokens": 5,
                                      "prompt_tokens_details": {"cached_tokens": 0}}}]
      self.reply(200, b"".join(map(sse, ch)) + b"data: [DONE]\n\n", "text/event-stream")


port = int(sys.argv[sys.argv.index("--port") + 1])
ThreadingHTTPServer(("127.0.0.1", port), fake).serve_forever()
'''


class test_record(unittest.TestCase):
   def setUp(self):
      self.tmp = tempfile.TemporaryDirectory()
      self.d = Path(self.tmp.name)
      self.srv = self.d / "fake_server"
      self.srv.write_text(FAKE)
      self.srv.chmod(self.srv.stat().st_mode | stat.S_IXUSR)

   def tearDown(self):
      self.tmp.cleanup()

   def go(self, mode, name, *extra):
      out = io.StringIO()
      err = io.StringIO()
      with mock.patch.dict(os.environ, {"FAKE_MODE": mode}), redirect_stdout(out), \
           redirect_stderr(err):
         rc = record.main(["--model", "m.gguf", "--set", "0", "--out", str(self.d / name),
                           "--ns-server", str(self.srv), *extra])
      return rc, out.getvalue(), err.getvalue()

   def test_ok(self):
      rc, out, _ = self.go("ok", "a")
      self.assertEqual(rc, 0)
      d = self.d / "a"
      self.assertEqual(sorted(os.listdir(d)), ["agents.err", "agents.out", "record.json",
                                               "server.err", "trace.jsonl"])
      rec = json.loads((d / "record.json").read_text())
      want = [str(self.srv), "m.gguf", "--ctx", "16384", "--slots", "4", "--batch", "512",
              "--prefill", "256", "--hold", "128"]
      self.assertEqual(rec["cmd"], want)
      self.assertEqual({k: rec[k] for k in ("set", "rc", "srv_rc", "low_mem")},
                       {"set": 0, "rc": 0, "srv_rc": None, "low_mem": False})
      self.assertIsNotNone(rec["end_rc"])
      self.assertEqual(json.loads(out)["rc"], 0)
      argv = json.loads((d / "server.err").read_text().splitlines()[0])
      self.assertEqual(argv[:-2], want[1:])
      self.assertEqual(argv[-2], "--port")
      trace = [json.loads(x) for x in (d / "trace.jsonl").read_text().splitlines()]
      self.assertEqual(len(trace), 12)
      self.assertEqual(sorted({(r["agent"], r["task"]) for r in trace}),
                       [(i, t) for i in range(4) for t in range(3)])
      self.assertIn("# requests=12", (d / "agents.out").read_text().splitlines())
      with self.assertRaises(FileExistsError):
         self.go("ok", "a")
      self.assertEqual(json.loads((d / "record.json").read_text()), rec)

   def test_flags(self):
      rc, _, _ = self.go("ok", "g", "--limit-mb", "5", "--reserve-mb", "6", "--n-ctx", "8192",
                         "--n-batch", "256", "--n-prefill", "512", "--n-hold", "0")
      self.assertEqual(rc, 0)
      rec = json.loads((self.d / "g/record.json").read_text())
      self.assertEqual(rec["cmd"][1:], ["m.gguf", "--ctx", "8192", "--slots", "4", "--batch",
                                        "256", "--prefill", "512", "--hold", "0", "--limit-mb",
                                        "5", "--reserve-mb", "6"])

   def test_tasks(self):
      tasks = self.d / "tasks.json"
      tasks.write_text(json.dumps({"sets": [[["a"]], [["b", "c"], ["d"]]]}))
      rc, _, _ = self.go("ok", "j", "--tasks", str(tasks), "--set", "1")
      self.assertEqual(rc, 0)
      rec = json.loads((self.d / "j/record.json").read_text())
      self.assertEqual((rec["set"], rec["cmd"][4:6]), (1, ["--slots", "2"]))
      trace = [json.loads(x) for x in (self.d / "j/trace.jsonl").read_text().splitlines()]
      self.assertEqual(sorted((r["agent"], r["task"]) for r in trace), [(0, 0), (0, 1), (1, 0)])

   def test_die(self):
      rc, out, _ = self.go("die", "b")
      self.assertEqual(rc, 1)
      rec = json.loads((self.d / "b/record.json").read_text())
      self.assertEqual((rec["rc"], rec["srv_rc"], rec["end_rc"]), (-1, 3, 3))
      self.assertFalse((self.d / "b/agents.out").exists())

   def test_fail(self):
      rc, _, _ = self.go("fail", "c")
      self.assertEqual(rc, 1)
      rec = json.loads((self.d / "c/record.json").read_text())
      self.assertEqual((rec["rc"], rec["srv_rc"]), (1, None))
      trace = [json.loads(x) for x in (self.d / "c/trace.jsonl").read_text().splitlines()]
      self.assertEqual(len(trace), 4)
      self.assertTrue(all("HTTP 500" in r["err"] for r in trace))

   def test_hang(self):
      rc, _, _ = self.go("hang", "d", "--timeout", "2")
      self.assertEqual(rc, 1)
      rec = json.loads((self.d / "d/record.json").read_text())
      self.assertEqual(rec["rc"], "timeout")
      self.assertLess(rec["secs"], 30)

   def test_refuse(self):
      with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
         record.main(["--model", "m", "--set", "7", "--out", str(self.d / "e")])
      with mock.patch.object(run, "why_stop", return_value="low") as why:
         rc, _, err = self.go("ok", "f", "--want-drops", "9", "--min-free-mib", "4096")
      why.assert_called_once_with(4096, 9)
      self.assertEqual(rc, 1)
      self.assertIn("not started: low", err)
      self.assertFalse((self.d / "f").exists())

   def test_drops(self):
      stats = {"end_drops": 8}
      with mock.patch.object(run, "why_stop", return_value=""), \
           mock.patch.object(run.monitor, "stats", lambda _: stats):
         rc, _, err = self.go("ok", "h", "--want-drops", "8")
         self.assertEqual((rc, err), (0, ""))
         stats["end_drops"] = 9
         rc, _, err = self.go("ok", "i", "--want-drops", "8")
      self.assertEqual(rc, 1)
      self.assertIn("the cache-clear count is not 8", err)
      self.assertEqual(json.loads((self.d / "i/record.json").read_text())["end_drops"], 9)


if __name__ == "__main__":
   unittest.main()

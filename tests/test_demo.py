import io
import json
import stat
import sys
import tempfile
import unittest
import xml.etree.ElementTree as et
from contextlib import redirect_stdout
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demo"))
import dash
import render

STATS = {"cells": 16384, "used": 5000, "reserved": 7000, "idle": 1200, "shared": 1203,
         "active": 4, "waiting": 1, "nodes": 25, "hit": 900, "skip": 300, "dedup": 50,
         "evict": 0, "jobs": 5, "max_jobs": 16}
TASKS = [["a", "b", "c"], ["d", "e", "f"]]
CFG = {"tasks": TASKS, "label": "board", "n_ctx": 16384, "n_prefill": 256, "n_hold": 128,
       "set": 0}

FAKE = r'''#!/usr/bin/env python3
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

print(json.dumps(sys.argv[1:]), file=sys.stderr, flush=True)
STATS = %s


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
      self.reply(200, json.dumps(STATS if self.path == "/stats" else {}).encode(),
                 "application/json")

   def do_POST(self):
      self.rfile.read(int(self.headers["Content-Length"]))
      if self.path == "/v1/completions":
         return self.reply(200, b"{}", "application/json")
      STATS["hit"] += 3
      ch = [{"prompt_token_ids": [1, 2, 3], "choices": [{"index": 0, "delta": {
               "role": "assistant", "content": "Fine."}, "token_ids": [5],
               "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "token_ids": [128009],
                          "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2,
                                      "total_tokens": 5,
                                      "prompt_tokens_details": {"cached_tokens": 2}}}]
      self.reply(200, b"".join(map(sse, ch)) + b"data: [DONE]\n\n", "text/event-stream")


port = int(sys.argv[sys.argv.index("--port") + 1])
ThreadingHTTPServer(("127.0.0.1", port), fake).serve_forever()
''' % json.dumps(STATS)


def rec(agent, task, step, kind="call", tool="read_file", ok=True, text=None, **kw):
   r = {"agent": agent, "task": task, "step": step, "kind": kind, "tool": tool, "ok": ok,
        "text": text or '{"name": "read_file", "parameters": {"path": "a.py"}}',
        "send": 1.0, "first": 1.25, "n_cached": 10, "n_prompt": 20}
   return {**r, **kw}


def text(ln):
   return "".join(t for t, _ in ln)


class test_demo(unittest.TestCase):
   def test_bar(self):
      def widths(spans):
         return [(len(t), st) for t, st in spans]

      self.assertEqual(widths(dash.bar([(1, "use"), (1, "idle")], 4)),
                       [(10, "bar:use"), (10, "bar:idle"), (20, "bar:free")])
      self.assertEqual(widths(dash.bar([(2, "use"), (2, "idle")], 4)),
                       [(20, "bar:use"), (20, "bar:idle")])
      self.assertEqual(widths(dash.bar([(5, "use")], 4)), [(40, "bar:use")])
      self.assertEqual(widths(dash.bar([(1, "use")], 0)), [(40, "bar:free")])
      self.assertEqual(widths(dash.bar([(1, "use"), (-3, "idle")], 1000)), [(40, "bar:free")])
      spans = dash.bar([(3, "use"), (3, "idle"), (3, "rsv")], 10)
      self.assertEqual([n for n, _ in widths(spans)], [12, 12, 12, 4])

   def test_clip(self):
      ln = [("x" * 60, ""), ("y" * 60, "dim"), ("z", "")]
      out = dash.clip(ln)
      self.assertEqual(len(text(out)), dash.WIDTH)
      self.assertEqual(out[-1], ("y" * 39 + "…", "dim"))
      self.assertEqual(dash.clip([("x" * 100, ""), ("y", "")]), [("x" * 100, "")])
      self.assertEqual(dash.clip([("ab", "")], 1), [("…", "")])

   def test_tail(self):
      with tempfile.TemporaryDirectory() as d:
         p = Path(d) / "trace.jsonl"
         tl = dash.tail(p)
         self.assertEqual(tl.read(), [])
         line = json.dumps({"agent": 0, "prompt": [1, 2, 3], "reply": [4], "text": "hi"})
         with open(p, "w") as f:
            f.write(line[:10])
            f.flush()
            self.assertEqual(tl.read(), [])
            f.write(line[10:] + "\n" + line[:5])
            f.flush()
            self.assertEqual(tl.read(), [{"agent": 0, "text": "hi", "n_prompt": 3,
                                          "n_reply": 1}])
            f.write(line[5:] + "\n")
         self.assertEqual(len(tl.read()), 1)
         tl.close()

   def test_agents(self):
      def row(recs, over=False):
         return text(dash.agent_line(0, recs, 3, over))

      self.assertIn("1 of 3  asking", row([]))
      self.assertIn("stopped", row([], True))
      r = row([rec(0, 0, 0)])
      self.assertIn("1 of 3  asking", r)
      self.assertIn("250 ms", r)
      self.assertIn("10 / 20", r)
      self.assertIn("ok      read_file(path=a.py)", r)
      self.assertIn("2 of 3  asking", row([rec(0, 0, 1, kind="answer", text="It\nis.")]))
      self.assertIn("answered  It is.", row([rec(0, 0, 1, kind="answer", text="It\nis.")]))
      self.assertIn("3 of 3  done", row([rec(0, 2, 0, kind="answer", text="x")], True))
      limit = row([rec(0, 2, 5, tool=None, ok=None)])
      self.assertIn("3 of 3  done", limit)
      self.assertIn("call limit", limit)
      self.assertIn("2 of 3  asking", row([rec(0, 1, 0)]))
      self.assertIn("failed  malformed call  {oops", row([rec(0, 1, 0, tool=None, ok=False,
                                                               text="{oops")]))
      self.assertIn("failed  run_tests()", row([rec(0, 1, 0, tool="run_tests", ok=False,
                                                     text='{"name": "run_tests"}')]))
      err = row([rec(0, 0, 0), {"agent": 0, "task": 1, "step": 0, "err": "HTTP 500"}])
      self.assertIn("2 of 3  error", err)
      self.assertIn("HTTP 500", err)

   def test_totals(self):
      self.assertIn("no finished requests", text(dash.totals_line([])))
      recs = [rec(0, 0, 0, first=2.0), rec(1, 0, 0, first=1.5), rec(0, 0, 1, first=1.1,
                                                                    n_cached=30, n_prompt=40)]
      t = text(dash.totals_line(recs))
      self.assertIn("first request 750 ms", t)
      self.assertIn("later 100 ms", t)
      self.assertIn("3 requests, 62% of prompt tokens cached", t)

   def test_frame(self):
      mi = {"MemTotal": 8_000_000, "MemAvailable": 3_000_000}
      s0 = {"hit": 100}
      recs = [rec(0, 0, 0), rec(1, 0, 0, kind="answer", text="x" * 300)]
      lines = dash.frame(12.34, CFG, STATS, s0, (mi, 5_500_000_000, 0), recs, False)
      self.assertTrue(all(len(text(ln)) <= dash.WIDTH for ln in lines))
      self.assertEqual(len(text(lines[0])), dash.WIDTH)
      all_txt = "\n".join(text(ln) for ln in lines)
      for want in ("12.3 s", "board", "ctx 16,384 cells", "4,883 of 6,676 MiB, peak 5,245",
                   "swapped out 0", "7,000 of 16,384 committed", "in use 3,800",
                   "cached 1,200", "reserved 2,000", "free 9,384", "1,203 cells saved",
                   "reused 800", "joined 300", "deduped 50", "running 4 of 2",
                   "waiting for cells 1", "open 5 of 16", "first request 250 ms"):
         self.assertIn(want, all_txt)
      self.assertTrue(text(lines[-3]).endswith("…"))
      bare = "\n".join(text(ln) for ln in dash.frame(0, CFG, None, {}, None, [], True))
      self.assertIn("/proc/meminfo isn't available", bare)
      self.assertIn("/stats didn't answer", bare)
      warn = dash.mem_line(({"MemTotal": 8_000_000, "MemAvailable": 1_000_000}, 0, 3))
      self.assertIn(("3", "err"), warn)
      self.assertTrue(any(st == "bar:err" for _, st in warn))

   def test_ansi(self):
      self.assertEqual(dash.xterm("#303030"), 236)
      self.assertEqual(dash.xterm("#efefef"), 255)
      self.assertEqual(dash.xterm("#338ced"), 16 + 36 * 1 + 6 * 2 + 5)
      out = dash.ansi([[("hi", "bold"), ("x", "bar:use")], []])
      self.assertTrue(out.startswith("\x1b[H") and out.endswith("\x1b[J"))
      self.assertEqual(out.count("\x1b[K\n"), 2)
      self.assertIn("\x1b[0;1;38;5;255mhi", out)

   def test_stats_down(self):
      self.assertIsNone(dash.get_stats(dash.run.free_port()))

   def test_render(self):
      a = [[("a", "")]]
      b = [[("bb", "bold"), ("x" * 4, "bar:use"), (dash.SWATCH, "idle"), ("  c", "dim")]]
      frames = [{"t": 0, "lines": a}, {"t": 0.25, "lines": a}, {"t": 0.5, "lines": b},
                {"t": 0.6, "lines": a}, {"t": 1.0, "lines": b}]
      def merged(*args):
         return [(ln, round(d, 6)) for ln, d in render.merge(frames, *args)]

      self.assertEqual(merged(4, 3, 1), [(a, 0.5), (b, 3.5)])
      self.assertEqual(merged(100, 3, 2), [(a, 0.25), (b, 0.05), (a, 0.2), (b, 3)])
      doc = render.svg(render.merge(frames, 100, 3, 1), "note")
      root = et.fromstring(doc)
      ns = "{http://www.w3.org/2000/svg}"
      ids = {g.get("id") for g in root.iter(ns + "g") if g.get("id")}
      uses = [u.get("href")[1:] for u in root.iter(ns + "use")]
      self.assertEqual(len(ids), 2)
      self.assertEqual(len(uses), 4)
      self.assertTrue(set(uses) <= ids)
      self.assertEqual(doc.count("transform:translateY"), 5)
      self.assertIn('x="86.2" class="c2">c</text>', doc)
      self.assertIn('textLength="15.6" class="c1">bb</text>', doc)
      self.assertIn('width="29.2"', doc)

   def test_end_to_end(self):
      with tempfile.TemporaryDirectory() as d:
         d = Path(d)
         srv = d / "fake_server"
         srv.write_text(FAKE)
         srv.chmod(srv.stat().st_mode | stat.S_IXUSR)
         out = d / "out"
         buf = io.StringIO()
         with redirect_stdout(buf):
            rc = dash.main(["--model", "m.gguf", "--out", str(out), "--ns-server", str(srv),
                            "--hz", "20", "--label", "test"])
         self.assertEqual(rc, 0, (out / "agents.err").read_text())
         summary = json.loads((out / "summary.json").read_text())
         self.assertEqual(summary["rc"], 0)
         self.assertEqual(summary["stats"]["hit"], 900 + 3 * 12)
         argv = json.loads((out / "server.err").read_text().splitlines()[0])
         self.assertEqual(argv[:9], ["m.gguf", "--ctx", "16384", "--slots", "4", "--batch",
                                     "512", "--prefill", "256"])
         trace = (out / "trace.jsonl").read_text().splitlines()
         self.assertEqual(len(trace), 12)
         frames = [json.loads(ln) for ln in (out / "frames.jsonl").read_text().splitlines()]
         self.assertEqual(len(frames), summary["frames"])
         end = "\n".join(text(ln) for ln in frames[-1]["lines"])
         self.assertEqual(end.count("done"), 4)
         self.assertIn("12 requests, 67% of prompt tokens cached", end)
         self.assertIn("reused 36", end)
         svg = d / "demo.svg"
         with redirect_stdout(buf):
            self.assertEqual(render.main([str(out / "frames.jsonl"), str(svg)]), 0)
         et.fromstring(svg.read_text())


if __name__ == "__main__":
   unittest.main()

import http.client
import json
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import serve
import stream


def sse(msg):
   return b"data: " + (msg if isinstance(msg, bytes) else json.dumps(msg).encode()) + b"\n"


def usage(n_prompt, n_gen, n_cached=0):
   return {"prompt_tokens": n_prompt, "completion_tokens": n_gen,
           "prompt_tokens_details": {"cached_tokens": n_cached}}


def ns_piece(toks, why=None):
   return {"choices": [{"text": "", "finish_reason": why, "token_ids": toks}], "usage": None}


def ns_reply(toks, n_prompt=3, n_cached=0):
   end = {"choices": [], "usage": usage(n_prompt, len(toks), n_cached)}
   return [*(ns_piece([t]) for t in toks), ns_piece([], "length"), end, b"[DONE]"]


def ll_piece(tok, n):
   v = {"stop": False, "tokens": [tok], "tokens_predicted": n}
   return {"choices": [{"text": "", "finish_reason": None}], "__verbose": v}


def ll_end(n, n_prompt=3, n_cached=0, **extra):
   v = {"stop": True, "tokens": [], "tokens_predicted": n, "truncated": False, **extra}
   return {"choices": [{"text": "", "finish_reason": "length"}],
           "usage": usage(n_prompt, n, n_cached), "__verbose": v}


def timed(msgs, beg=10.0, step=0.5):
   return [(beg + step * (i + 1), sse(m)) for i, m in enumerate(msgs)]


def parse(api, msgs, n_gen, n_prompt=3):
   return stream.parse(api, timed(msgs), n_prompt, n_gen, 10.0)


class parse_test(unittest.TestCase):
   def test_ns(self):
      r = parse("ns", ns_reply([7, 8, 9], n_cached=2), 3)
      self.assertEqual((r.toks, r.n_cached, r.n_miss, r.late), ([7, 8, 9], 2, 0, False))
      self.assertEqual((r.ttft, r.total, r.stall), (500, 3000, 500))

   def test_llama(self):
      msgs = [ll_piece(7, 1), ll_piece(8, 2), ll_piece(9, 3), ll_end(3, n_cached=1), b"[DONE]"]
      r = parse("llama", msgs, 3)
      self.assertEqual((r.toks, r.n_cached, r.n_miss, r.late), ([7, 8, 9], 1, 0, False))
      self.assertEqual((r.ttft, r.total, r.stall), (500, 2500, 500))

   def test_empty_first_chunk_is_not_the_first_token(self):
      r = parse("ns", [ns_piece([]), *ns_reply([7])], 1)
      self.assertEqual((r.ttft, r.stall), (1000, 0))

   def test_stall(self):
      msgs = [sse(m) for m in ns_reply([7, 8, 9])]
      times = [10.1, 10.2, 10.9, 11, 11.1, 11.2]
      r = stream.parse("ns", list(zip(times, msgs)), 3, 3, 10.0)
      self.assertAlmostEqual(r.ttft, 100)
      self.assertAlmostEqual(r.stall, 700)
      self.assertAlmostEqual(r.total, 1200)

   def test_missing(self):
      F = stream.FILL
      mid = [ll_piece(7, 1), ll_piece(9, 3), ll_end(3), b"[DONE]"]
      r = parse("llama", mid, 3)
      self.assertEqual((r.toks, r.n_miss, r.late), ([7, F, 9], 1, False))
      r = parse("llama", [ll_piece(9, 3), ll_end(3), b"[DONE]"], 3)
      self.assertEqual((r.toks, r.n_miss, r.late, r.ttft), ([F, F, 9], 2, True, 500))
      r = parse("llama", [ll_piece(8, 2), ll_piece(9, 3), ll_end(3), b"[DONE]"], 3)
      self.assertEqual((r.toks, r.n_miss, r.late), ([F, 8, 9], 1, True))
      r = parse("llama", [ll_piece(7, 1), ll_end(3), b"[DONE]"], 3)
      self.assertEqual((r.toks, r.n_miss, r.late), ([7, F, F], 2, False))
      r = parse("llama", [ll_end(2), b"[DONE]"], 2)
      self.assertEqual((r.toks, r.n_miss, r.late, r.ttft), ([F, F], 2, True, 500))

   def test_comments_and_blank_lines(self):
      lines = timed(ns_reply([7]))
      lines[1:1] = [(10.6, b"\n"), (10.7, b":\n"), (10.8, b": ping\r\n")]
      self.assertEqual(stream.parse("ns", lines, 3, 1, 10.0).toks, [7])

   def test_errors(self):
      err = {"error": {"message": "no space", "code": 500}}
      for msgs in ([ns_piece([7]), err], [err], [ns_piece([7]), err, b"[DONE]"]):
         with self.assertRaisesRegex(serve.server_error, "no space"):
            parse("ns", msgs, 2)

   def test_cut(self):
      whole = ns_reply([7, 8])
      for n in range(len(whole)):
         with self.assertRaises(stream.cut_stream):
            parse("ns", whole[:n], 2)
      self.assertTrue(issubclass(stream.cut_stream, serve.LOST))

   def test_cut_inside_a_line(self):
      lines = timed(ns_reply([7, 8]))
      for i, (t, raw) in enumerate(lines):
         for n in range(1, len(raw)):
            with self.assertRaises(stream.cut_stream):
               stream.parse("ns", [*lines[:i], (t, raw[:n])], 3, 2, 10.0)

   def bad(self, api, msgs, n_gen=2, n_prompt=3):
      with self.assertRaises(RuntimeError) as e:
         parse(api, msgs, n_gen, n_prompt)
      self.assertNotIsInstance(e.exception, (serve.server_error, *serve.LOST))

   def test_bad(self):
      good = ns_reply([7, 8])
      parse("ns", good, 2)
      self.bad("ns", good, n_gen=3)
      self.bad("ns", good, n_gen=1)
      self.bad("ns", good, n_prompt=4)
      self.bad("ns", [*good, ns_piece([9])])
      self.bad("ns", [*good, b"[DONE]"])
      self.bad("ns", [*good[:2], *good[3:]])
      self.bad("ns", [*good[:3], good[4]])
      self.bad("ns", [*good[:3], ns_piece([]), *good[3:]])
      self.bad("ns", [*good[:3], ns_piece([], "length"), *good[3:]])
      self.bad("ns", [good[0], *good[2:]])
      self.bad("ns", [*good[:2], *good[1:]])
      self.bad("ns", [*good[:4], {"choices": []}, b"[DONE]"])
      self.bad("ns", [*good[:2], ns_piece([], "stop"), *good[3:]])
      self.bad("ns", [*good[:3], {"choices": [], "usage": usage(3, 1)}, b"[DONE]"])
      self.bad("llama", [ll_piece(7, 1), ll_piece(8, 1), ll_end(2), b"[DONE]"])
      self.bad("llama", [ll_piece(7, 1), ll_piece(8, 2), ll_end(1), b"[DONE]"])
      self.bad("llama", [ll_piece(7, 1), ll_piece(8, 2), ll_end(2, truncated=True), b"[DONE]"])
      with self.assertRaises(RuntimeError):
         stream.parse("ns", [(10.5, b"event: x\n"), *timed(good)], 3, 2, 10.0)

   def test_body(self):
      ns = stream.make_body("ns", [1, 2], 5, True)
      ll = stream.make_body("llama", [1, 2], 5, False)
      same = {"prompt": [1, 2], "max_tokens": 5, "stream": True,
              "stream_options": {"include_usage": True}, "ignore_eos": True}
      self.assertEqual(ns, {**same, "return_token_ids": True})
      self.assertEqual(ll, {**same, "verbose": True, "samplers": ["top_k"], "top_k": 1,
                            "cache_prompt": False})
      self.assertTrue(stream.make_body("llama", [1], 5, True)["cache_prompt"])


class handler(BaseHTTPRequestHandler):
   protocol_version = "HTTP/1.1"

   def log_message(self, *_):
      pass

   def chunk(self, data):
      self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
      self.wfile.flush()

   def do_POST(self):
      req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
      act = self.server.acts.pop(0) if self.server.acts else "ok"
      self.server.reqs.append((self.path, req))
      self.close_connection = True
      if isinstance(act, int):
         self.send_response(act)
         self.send_header("Content-Length", "2")
         self.end_headers()
         self.wfile.write(b"{}")
         return
      if act == "slow":
         time.sleep(0.3)
      self.send_response(200)
      self.send_header("Content-Type", "text/event-stream")
      self.send_header("Transfer-Encoding", "chunked")
      self.end_headers()
      n_gen = req["max_tokens"]
      msgs = ns_reply(list(range(1000, 1000 + n_gen)), len(req["prompt"]), 1)
      if act == "slow":
         time.sleep(0.3)
      for i, m in enumerate(msgs):
         if act == "cut" and i == 1:
            return
         if act == "cut line" and i == 1:
            self.chunk(sse(m)[:20])
            return
         if act == "error" and i == 1:
            self.chunk(sse({"error": {"message": "no space"}}))
            break
         if act == "slow" and i == 1:
            time.sleep(0.3)
         self.chunk(sse(m) + b"\n")
      self.chunk(b"")


class post_test(unittest.TestCase):
   def setUp(self):
      self.srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
      self.srv.acts = []
      self.srv.reqs = []
      self.port = self.srv.server_address[1]
      self.thr = threading.Thread(target=self.srv.serve_forever)
      self.thr.start()
      self.delay = stream.delay
      stream.delay = lambda k, rng: 0.2

   def tearDown(self):
      stream.delay = self.delay
      self.srv.shutdown()
      self.thr.join()
      self.srv.server_close()

   def ask(self, *acts, retries=None):
      self.srv.acts = list(acts)
      errs = []
      res = stream.ask(self.port, "ns", [1, 2, 3], 4, True, retries, None,
                       lambda k, e: errs.append((k, e)))
      return res, errs

   def test_post(self):
      (r, n_tries), errs = self.ask("slow")
      self.assertEqual((r.toks, r.n_cached, n_tries, errs), ([1000, 1001, 1002, 1003], 1, 1, []))
      self.assertTrue(550 < r.ttft < r.total - 250)
      self.assertTrue(250 < r.stall < r.total)
      self.assertEqual(self.srv.reqs,
                       [("/v1/completions", stream.make_body("ns", [1, 2, 3], 4, True))])

   def test_connect_is_not_timed(self):
      real = http.client.HTTPConnection.connect

      def connect(conn):
         time.sleep(0.5)
         real(conn)

      with mock.patch.object(http.client.HTTPConnection, "connect", connect):
         (r, _), _ = self.ask()
      self.assertTrue(r.ttft < r.total < 400)

   def test_no_retries(self):
      for act, err in ((503, serve.server_error), ("error", serve.server_error),
                       ("cut", stream.cut_stream), ("cut line", stream.cut_stream),
                       (400, RuntimeError)):
         with self.assertRaises(err):
            self.ask(act)

   def test_retries(self):
      for act in (503, "error", "cut", "cut line"):
         (r, n_tries), errs = self.ask(act, retries=2)
         self.assertEqual((n_tries, len(errs), errs[0][0]), (2, 1, 0))
         self.assertTrue(r.ttft > 190)
         self.assertEqual(isinstance(errs[0][1], serve.LOST), act in ("cut", "cut line"))
      res, errs = self.ask(500, 500, 500, retries=2)
      self.assertIsNone(res)
      self.assertEqual([k for k, _ in errs], [0, 1, 2])
      with self.assertRaises(RuntimeError) as e:
         self.ask(400, retries=2)
      self.assertNotIsInstance(e.exception, serve.server_error)

   def test_run(self):
      w = serve.workload([1, 2], [[(0, 2, [3]), (0, 3, [4, 5])], [(0, 1, [6])]])
      rows, wall, info = stream.run(self.port, "ns", w, True, None)
      self.assertEqual([r[:4] for r in rows], [(0, 0, 3, 2), (0, 1, 7, 3), (1, 0, 3, 1)])
      self.assertTrue(wall > 0)
      self.assertEqual(info, {"total": 3, "done": 3, "failed": 0, "errors": 0, "lost": 0,
                              "hit": 3, "missing": 0, "late": 0})
      prompts = [req["prompt"] for _, req in self.srv.reqs]
      self.assertEqual(prompts[0], serve.WARM)
      self.assertIn([1, 2, 3, 1000, 1001, 4, 5], prompts)
      self.assertEqual(len(prompts), 4)

   def test_failed_agent(self):
      w = serve.workload([1, 2], [[(0, 2, [3]), (0, 3, [4, 5]), (0, 1, [6])]])
      self.srv.acts = ["ok", "ok", 500, "cut", 500]
      rows, _, info = stream.run(self.port, "ns", w, True, 2)
      self.assertEqual(len(rows), 1)
      self.assertEqual((info["done"], info["failed"], info["errors"], info["lost"]), (1, 1, 3, 1))
      self.assertEqual(info["min_err_turn"], 1)


if __name__ == "__main__":
   unittest.main()

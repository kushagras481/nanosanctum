import io
import json
import os
import random
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import serve
import trace as tr

E = 128009
S = [128000, 1, 2, 3]
H = [7, 8]


def rec(agent, task, step, prompt, reply, why, send, end):
   return {"agent": agent, "task": task, "step": step, "send": send, "first": send + 0.01,
           "end": end, "prompt": prompt, "reply": reply, "why": why, "text": "x"}


def sample():
   p0 = S + [10, 11] + H
   p1 = p0 + [50, 51] + [E, 30, 31] + H
   p2 = p1 + [E, 40] + H
   p3 = p2 + [60, 99] + [E, 41] + H
   q0 = S + [20] + H
   return [
      rec(0, 0, 0, p0, [50, 51, E], "stop", 0.001, 0.5),
      rec(0, 0, 1, p1, [E], "stop", 0.6, 0.7),
      rec(0, 1, 0, p2, [60, 61, 62], "length", 0.75, 1.0),
      rec(0, 1, 1, p3, [70, 128008], "stop", 1.25, 1.5),
      rec(1, 0, 0, q0, [80, 128001], "stop", 0.002, 0.3),
      {"agent": 1, "task": 0, "step": 1, "err": "bad_reply('HTTP 500')"},
      {"agent": 2, "task": 0, "step": 0, "err": "ConnectionResetError()"},
   ]


class test_convert(unittest.TestCase):
   def test_lcp(self):
      self.assertEqual(tr.lcp([[1, 2, 3], [1, 2]]), [1, 2])
      self.assertEqual(tr.lcp([[1, 2], [1, 2, 3]]), [1, 2])
      self.assertEqual(tr.lcp([[1, 2], [1, 3], [1, 2]]), [1])
      self.assertEqual(tr.lcp([[4], [5]]), [])

   def test_sample(self):
      recs = sample()
      random.Random(1).shuffle(recs)
      sys_, turns, info = tr.convert(recs)
      self.assertEqual(sys_, S)
      self.assertEqual(turns, [
         [(1, 2, [10, 11] + H),
          (150, 3, [E, 30, 31] + H + [E, 40] + H),
          (250, 1, [E, 41] + H)],
         [(2, 1, [20] + H)],
      ])
      self.assertEqual({k: info[k] for k in ("requests", "errors", "merged", "dropped", "retok",
                                             "retok_extra", "agents", "turns", "sys")},
                       {"requests": 5, "errors": 2, "merged": 1, "dropped": 0, "retok": 1,
                        "retok_extra": 1, "agents": 2, "turns": 4, "sys": 4})
      self.assertEqual(info["ctx"], [26, 7])
      self.assertEqual(info["ctx_sum"], 33)
      self.assertEqual(info["prompt"], {"p50": 13.5, "max": 26})
      self.assertEqual(info["gen"], {"p50": 1.5, "max": 3})
      self.assertEqual(info["wait_ms"], {"p50": 76, "max": 250})

   def test_replay_matches(self):
      sys_, turns, _ = tr.convert(sample())
      recs = [r for r in sample() if "err" not in r]
      for i, ts in enumerate(turns):
         toks = list(sys_)
         rs = [r for r in recs if r["agent"] == i and r["reply"] != [E]]
         for (_, n_gen, msg), r in zip(ts, rs):
            toks += msg
            n = len(toks)
            if r["prompt"] != toks:
               self.assertEqual(r["step"], 1)
               self.assertEqual(r["prompt"][-4:], toks[-4:])
            toks += r["reply"][:n_gen]
            self.assertEqual(len(toks), n + n_gen)

   def test_ctx_limit(self):
      tr.convert(sample(), 33)
      with self.assertRaisesRegex(tr.bad_trace, r"\[26, 7\] add up to more than 32"):
         tr.convert(sample(), 32)

   def test_rejects(self):
      def bad(i, **kw):
         recs = sample()
         recs[i] = {**recs[i], **kw}
         return recs
      p1 = sample()[1]["prompt"]
      cases = [
         (bad(1, prompt=[9] + p1[1:]), "doesn't start with the previous prompt"),
         (bad(1, prompt=p1[:7]), "doesn't start with the previous prompt"),
         (bad(1, prompt=p1[:9]), "no end-of-turn token"),
         (bad(1, prompt=[t for t in p1 if t != E]), "no end-of-turn token"),
         (bad(0, reply=[50, 51]), "a 'stop' reply can't end in \\[51\\]"),
         (bad(0, reply=[50, 7]), "can't end in \\[7\\]"),
         (bad(0, reply=[]), "can't end in \\[\\]"),
         (bad(2, reply=[], why="length"), "a 'length' reply"),
         (bad(0, why=None), "a None reply"),
         (bad(1, send=0.49), "agent 0 task 0 step 1: sent before the previous reply ended"),
         (bad(4, send=-0.001), "sent before"),
         (bad(4, prompt=[5] + S[1:] + [20] + H), "share no prefix"),
         (sample()[-2:], "the trace has no requests"),
         ([], "the trace has no requests"),
      ]
      for recs, msg in cases:
         with self.assertRaisesRegex(tr.bad_trace, msg):
            tr.convert(recs)

   def test_sys_cut(self):
      recs = sample()
      recs[4]["prompt"] = S[:3] + [9] + recs[4]["prompt"][4:]
      sys_, turns, _ = tr.convert(recs)
      self.assertEqual(sys_, S[:3])
      self.assertEqual(turns[0][0][2], [3, 10, 11] + H)
      self.assertEqual(turns[1][0][2], [9, 20] + H)
      recs = [r for r in sample() if r.get("agent") == 1]
      sys_, turns, _ = tr.convert(recs)
      self.assertEqual((sys_, turns), (S + [20] + H, [[(2, 1, [])]]))

   def test_empty(self):
      recs = sample()[:2]
      sys_, turns, info = tr.convert(recs)
      self.assertEqual((sys_, turns), (S + [10, 11] + H, [[(1, 2, [])]]))
      self.assertEqual((info["merged"], info["dropped"]), (0, 1))
      recs = [rec(0, 0, 0, S + H, [E], "stop", 0.0, 0.1), sample()[4]]
      sys_, turns, info = tr.convert(recs)
      self.assertEqual(turns, [[(2, 1, [20] + H)]])
      self.assertEqual((info["agents"], info["dropped"]), (1, 1))
      with self.assertRaisesRegex(tr.bad_trace, "no request generated a token"):
         tr.convert(recs[:1])

   def test_two_empty(self):
      p0 = S + H
      p1 = p0 + [E, 5] + H
      p2 = p1 + [E, 6] + H
      recs = [rec(0, 0, 0, p0, [E], "stop", 0.004, 0.1),
              rec(0, 0, 1, p1, [128008], "stop", 0.2, 0.3),
              rec(0, 1, 0, p2, [9, E], "stop", 0.35, 0.5)]
      sys_, turns, info = tr.convert(recs)
      self.assertEqual(turns, [[(4 + 100 + 50, 1, [E, 5] + H + [E, 6] + H)]])
      self.assertEqual(sys_, S + H)
      self.assertEqual(info["merged"], 2)


class test_files(unittest.TestCase):
   def test_round_trip(self):
      with tempfile.TemporaryDirectory() as d:
         src = Path(d) / "t.jsonl"
         src.write_text("".join(json.dumps(r) + "\n" for r in sample()) + "\n")
         dst = Path(d) / "w.txt"
         out = io.StringIO()
         with redirect_stdout(out):
            self.assertEqual(tr.main([str(src), "--out", str(dst)]), 0)
         w = serve.load(dst)
         sys_, turns, info = tr.convert(sample())
         self.assertEqual((w.sys, w.turns), (sys_, turns))
         lines = out.getvalue().splitlines()
         self.assertIn("# merged=1", lines)
         self.assertIn("# ctx=[26, 7]", lines)
         self.assertEqual(len(lines), len(info))
         with redirect_stdout(io.StringIO()), self.assertRaises(FileExistsError):
            tr.main([str(src), "--out", str(dst)])
         self.assertEqual(serve.load(dst).turns, turns)

   def test_rejected(self):
      with tempfile.TemporaryDirectory() as d:
         src = Path(d) / "t.jsonl"
         src.write_text("".join(json.dumps(r) + "\n" for r in sample()))
         err = io.StringIO()
         with redirect_stderr(err), redirect_stdout(io.StringIO()):
            rc = tr.main([str(src), "--out", str(Path(d) / "w.txt"), "--n-ctx", "32"])
         self.assertEqual(rc, 1)
         self.assertIn("rejected: the agents' largest contexts", err.getvalue())
         self.assertEqual(os.listdir(d), ["t.jsonl"])


if __name__ == "__main__":
   unittest.main()

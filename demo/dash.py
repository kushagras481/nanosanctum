import argparse
import json
import platform
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "agents"))
import agents
import run

AGENTS = ROOT / "agents" / "agents.py"
TASKS = ROOT / "agents" / "tasks.json"
DT_MODEL = Path("/proc/device-tree/model")
MODEL = "Llama 3.2 3B Instruct Q4_K_M"
LIMIT = 7_000_000_000
MIB = 1 << 20
WIDTH = 100
BAR = 40
LEFT = 10
STATS_S = 5
BLOCK = "█"
SWATCH = "■"
COLORS = {"": "#efefef", "bold": "#efefef", "dim": "#9c9c9c", "ok": "#0aac23",
          "err": "#dc3c3d", "warn": "#fbb315", "use": "#338ced", "idle": "#e76624",
          "rsv": "#00a888", "free": "#303030"}
COLS = (("agent", 7, False), ("task", 8, False), ("now", 9, False), ("ttft", 9, True),
        ("cached / prompt", 18, True))


def num(n):
   return f"{n:,}"


def label(txt):
   return (txt.ljust(LEFT), "dim")


def flat(txt):
   return " ".join(str(txt).split())


def host_label():
   try:
      return flat(DT_MODEL.read_text().replace("\x00", ""))
   except OSError:
      return f"{platform.system()} {platform.machine()}"


def clip(spans, width=WIDTH):
   out = []
   room = width
   for txt, st in spans:
      if len(txt) > room:
         if room > 0:
            out.append((txt[:room - 1] + "…", st))
         break
      out.append((txt, st))
      room -= len(txt)
   return out


def bar(parts, cap):
   out = []
   done = acc = 0
   for n, key in parts:
      acc += max(n, 0)
      end = min(BAR, round(acc * BAR / cap)) if cap > 0 else 0
      if end > done:
         out.append((BLOCK * (end - done), "bar:" + key))
         done = end
   if done < BAR:
      out.append((BLOCK * (BAR - done), "bar:free"))
   return out


def slim(r):
   out = {k: v for k, v in r.items() if k not in ("prompt", "reply")}
   if "prompt" in r:
      out["n_prompt"] = len(r["prompt"])
      out["n_reply"] = len(r["reply"])
   return out


class tail:
   def __init__(self, path):
      self.path = path
      self.f = None
      self.buf = ""

   def read(self):
      if self.f is None:
         if not self.path.exists():
            return []
         self.f = open(self.path)
      self.buf += self.f.read()
      *done, self.buf = self.buf.split("\n")
      return [slim(json.loads(ln)) for ln in done if ln.strip()]

   def close(self):
      if self.f is not None:
         self.f.close()


def ttft_ms(r):
   return (r["first"] - r["send"]) * 1000


def ends_task(r):
   return r["kind"] == "answer" or r["step"] == agents.MAX_CALLS - 1


def did(r):
   if "err" in r:
      return [(flat(r["err"]), "err")]
   if r["kind"] == "answer":
      return [("answered  ", "dim"), (flat(r["text"]), "")]
   if r["ok"] is None:
      return [("call limit  ", "warn"), (flat(r["text"]), "dim")]
   st = ("ok      ", "ok") if r["ok"] else ("failed  ", "err")
   if r["tool"] is None:
      return [st, ("malformed call  ", ""), (flat(r["text"]), "dim")]
   try:
      args = json.loads(r["text"]).get("parameters") or {}
   except (ValueError, AttributeError):
      args = {}
   if isinstance(args, dict):
      arg = ", ".join(f"{k}={flat(v)}" for k, v in args.items())
   else:
      arg = flat(args)
   return [st, (f"{r['tool']}({arg})", "")]


def cell(txt, w, right):
   return txt.rjust(w) if right else txt.ljust(w)


def agent_line(i, mine, n_tasks, over):
   last = mine[-1] if mine else None
   if last is None:
      task = 0
   elif "err" in last or not ends_task(last):
      task = last["task"]
   else:
      task = min(last["task"] + 1, n_tasks - 1)
   if last is not None and "err" in last:
      now = ("error", "err")
   elif last is not None and last["task"] == n_tasks - 1 and ends_task(last):
      now = ("done", "ok")
   elif over:
      now = ("stopped", "warn")
   else:
      now = ("asking", "bold")
   w = [c[1] for c in COLS]
   out = [(cell(str(i), w[0], False), ""), (cell(f"{task + 1} of {n_tasks}", w[1], False), ""),
          (cell(now[0], w[2], False), now[1])]
   if last is None or "err" in last:
      out += [(cell("-", w[3], True) + cell("-", w[4], True), "dim")]
   else:
      out += [(cell(f"{ttft_ms(last):,.0f} ms", w[3], True), ""),
              (cell(f"{num(last['n_cached'])} / {num(last['n_prompt'])}", w[4], True), "")]
   return out + [("   ", "")] + (did(last) if last else [])


def agent_lines(recs, tasks, over):
   head = "".join(cell(t, w, right) for t, w, right in COLS) + "   last request"
   rows = [[(head, "dim")]]
   for i, ts in enumerate(tasks):
      rows.append(agent_line(i, [r for r in recs if r["agent"] == i], len(ts), over))
   return rows


def mean(xs):
   return sum(xs) / len(xs)


def totals_line(recs):
   ok = [r for r in recs if "err" not in r]
   if not ok:
      return [label("ttft mean"), ("no finished requests yet", "dim")]
   seen = set()
   first = []
   later = []
   for r in ok:
      (later if r["agent"] in seen else first).append(ttft_ms(r))
      seen.add(r["agent"])
   out = [label("ttft mean"), ("first request ", "dim"), (f"{mean(first):,.0f} ms", "bold")]
   if later:
      out += [("   later ", "dim"), (f"{mean(later):,.0f} ms", "bold")]
   n_cached = sum(r["n_cached"] for r in ok)
   n_prompt = sum(r["n_prompt"] for r in ok)
   return out + [("   ", ""), (num(len(ok)), "bold"), (" requests, ", "dim"),
                 (f"{100 * n_cached / n_prompt:.0f}%", "bold"),
                 (" of prompt tokens cached", "dim")]


def mem_line(mem):
   if mem is None:
      return [label("memory"), ("/proc/meminfo isn't available on this host", "dim")]
   mi, peak, n_out = mem
   used = (mi["MemTotal"] - mi["MemAvailable"]) * 1024
   key = "err" if used > LIMIT else "warn" if used > 0.9 * LIMIT else "use"
   return [label("memory"), *bar([(used, key)], LIMIT), ("  ", ""),
           (f"{used / MIB:,.0f}", "bold"), (f" of {LIMIT / MIB:,.0f} MiB, peak ", "dim"),
           (f"{peak / MIB:,.0f}", "bold"), ("   swapped out ", "dim"),
           (num(n_out), "ok" if n_out == 0 else "err")]


def stat_lines(s, s0, n_slots):
   if s is None:
      return [[label("kv cells"), ("/stats didn't answer", "err")]]
   cap = s["cells"]
   idle = s["idle"]
   use = s["used"] - idle
   rsv = s["reserved"] - s["used"]
   free = cap - s["reserved"]
   d = {k: s[k] - s0.get(k, 0) for k in ("hit", "skip", "dedup", "evict")}
   wait = s["waiting"]
   return [
      [label("kv cells"), *bar([(use, "use"), (idle, "idle"), (rsv, "rsv")], cap), ("  ", ""),
       (num(s["reserved"]), "bold"), (f" of {num(cap)} committed", "dim")],
      [label(""), (SWATCH, "use"), (f" in use {num(use)}   ", ""), (SWATCH, "idle"),
       (f" cached {num(idle)}   ", ""), (SWATCH, "rsv"), (f" reserved {num(rsv)}   ", ""),
       (SWATCH, "free"), (f" free {num(free)}", "")],
      [label("shared"), (num(s["shared"]), "bold"),
       (" cells saved: running requests read one stored copy of a common prefix", "dim")],
      [label("cache"), ("reused ", "dim"), (num(d["hit"]), "bold"), ("   joined ", "dim"),
       (num(d["skip"]), "bold"), ("   deduped ", "dim"), (num(d["dedup"]), "bold"),
       ("   evicted ", "dim"), (num(d["evict"]), "bold"), (f"   {num(s['nodes'])} nodes", "dim")],
      [label("requests"), ("running ", "dim"), (f"{s['active']} of {n_slots}", "bold"),
       ("   waiting for cells ", "dim"), (str(wait), "warn" if wait else "bold"),
       ("   open ", "dim"), (f"{s['jobs']} of {s['max_jobs']}", "bold")],
   ]


def head_lines(t, cfg):
   left = [("NanoSanctum", "bold"),
           (f"  {len(cfg['tasks'])} tool-using agents sharing one ns_server", "dim")]
   clock = f"{t:6.1f} s"
   pad = WIDTH - sum(len(x) for x, _ in left) - len(clock)
   sep = (" · ", "dim")
   return [
      [*left, (" " * pad, ""), (clock, "bold")],
      [(cfg["label"], ""), sep, (MODEL, "")],
      [(f"ctx {num(cfg['n_ctx'])} cells", "dim"), sep, (f"prefill {cfg['n_prefill']}", "dim"),
       sep, (f"hold {cfg['n_hold']}", "dim"), sep, (f"task set {cfg['set']}", "dim")],
   ]


def frame(t, cfg, s, s0, mem, recs, over):
   lines = [*head_lines(t, cfg), [], mem_line(mem), *stat_lines(s, s0, len(cfg["tasks"])), [],
            *agent_lines(recs, cfg["tasks"], over), [], totals_line(recs)]
   return [clip(ln) for ln in lines]


def xterm(hexc):
   r, g, b = (int(hexc[i:i + 2], 16) for i in (1, 3, 5))
   if r == g == b:
      return 232 + min(max(round((r - 8) / 10), 0), 23)
   lvl = [0 if v < 48 else 1 if v < 115 else (v - 35) // 40 for v in (r, g, b)]
   return 16 + 36 * lvl[0] + 6 * lvl[1] + lvl[2]


def ansi(lines):
   out = ["\x1b[H"]
   for ln in lines:
      for txt, st in ln:
         bold = "1;" if st == "bold" else ""
         out.append(f"\x1b[0;{bold}38;5;{xterm(COLORS[st.split(':')[-1]])}m{txt}")
      out.append("\x1b[0m\x1b[K\n")
   return "".join(out) + "\x1b[J"


def get_stats(port):
   try:
      with urllib.request.urlopen(f"http://127.0.0.1:{port}/stats", timeout=STATS_S) as r:
         return json.loads(r.read())
   except (urllib.error.URLError, OSError, ValueError):
      return None


def mem_now(mon):
   if not mon.on:
      return None
   mi = run.read_kv(run.MEMINFO)
   low = min(mon.mins["MemAvailable"], mi["MemAvailable"])
   n_out = run.read_kv(run.VMSTAT)["pswpout"] - mon.vm["pswpout"]
   return mi, (mi["MemTotal"] - low) * 1024, n_out


def show(a, cmd, tasks, procs, mon):
   port = run.free_port()
   with open(a.out / "server.err", "w") as err:
      srv = run.start(procs, [*cmd, "--port", port], err, err)
   if not run.ready(port, srv):
      return "server not ready", None, 0
   s0 = get_stats(port) or {}
   ags = [sys.executable, "-B", AGENTS, "--port", port, "--set", a.set, "--tasks", a.tasks,
          "--out", a.out / "trace.jsonl"]
   with open(a.out / "agents.out", "w") as out, open(a.out / "agents.err", "w") as err:
      ag = run.start(procs, ags, out, err)
   cfg = {"tasks": tasks, "label": a.label, "n_ctx": a.n_ctx, "n_prefill": a.n_prefill,
          "n_hold": a.n_hold, "set": a.set}
   tl = tail(a.out / "trace.jsonl")
   tty = sys.stdout.isatty()
   recs = []
   last = None
   n = 0
   beg = time.monotonic()
   try:
      with open(a.out / "frames.jsonl", "w") as fr:
         while True:
            over = ag.poll() is not None
            t = time.monotonic() - beg
            s = get_stats(port)
            last = s or last
            recs += tl.read()
            lines = frame(t, cfg, s, s0, mem_now(mon), recs, over)
            fr.write(json.dumps({"t": round(t, 3), "lines": lines}) + "\n")
            n += 1
            if tty:
               sys.stdout.write(ansi(lines))
               sys.stdout.flush()
            if over:
               return ag.returncode, last, n
            if t > a.timeout:
               return "timeout", last, n
            t = time.monotonic() - beg
            time.sleep(max(0.0, (int(t * a.hz) + 1) / a.hz - t))
   finally:
      tl.close()


def main(argv=None):
   p = argparse.ArgumentParser()
   p.add_argument("--model", required=True)
   p.add_argument("--out", type=Path, required=True)
   p.add_argument("--set", type=int, default=0)
   p.add_argument("--tasks", type=Path, default=TASKS)
   p.add_argument("--ns-server", default="build/ns_server")
   p.add_argument("--n-ctx", type=int, default=16384)
   p.add_argument("--n-batch", type=int, default=512)
   p.add_argument("--n-prefill", type=int, default=256)
   p.add_argument("--n-hold", type=int, default=128)
   p.add_argument("--limit-mb", type=int, default=0)
   p.add_argument("--reserve-mb", type=int, default=0)
   p.add_argument("--floor-mib", type=int, default=250)
   p.add_argument("--hz", type=float, default=4)
   p.add_argument("--label", default=host_label())
   p.add_argument("--timeout", type=float, default=1800)
   p.set_defaults(retries=None)
   a = p.parse_args(argv)
   sets = json.loads(a.tasks.read_text())["sets"]
   if not 0 <= a.set < len(sets):
      p.error(f"--set must be from 0 to {len(sets) - 1}")
   if a.hz <= 0:
      p.error("--hz must be positive")
   a.out.mkdir(parents=True)
   if run.OOM_ADJ.exists():
      run.OOM_ADJ.write_text("1000")
   tasks = sets[a.set]
   cmd = run.ns_st_job(a, "", len(tasks), a.n_hold)["cmd"]
   procs = []
   tty = sys.stdout.isatty()
   if tty:
      sys.stdout.write("\x1b[?25l\x1b[2J")
   with run.monitor(a.floor_mib, procs) as mon:
      beg = time.monotonic()
      try:
         rc, last, n = show(a, cmd, tasks, procs, mon)
      except KeyboardInterrupt:
         rc, last, n = "interrupted", None, 0
      finally:
         run.stop(procs)
         if tty:
            sys.stdout.write("\x1b[0m\x1b[?25h")
            sys.stdout.flush()
      secs = time.monotonic() - beg
   rec = {"set": a.set, "rc": rc, "low_mem": mon.low, "secs": round(secs, 1), "frames": n,
          "stats": last, "cmd": [str(c) for c in cmd], **mon.stats()}
   (a.out / "summary.json").write_text(json.dumps(rec, indent=3) + "\n")
   print(json.dumps({k: v for k, v in rec.items() if k not in ("cmd", "stats")}))
   return 0 if rc == 0 and not mon.low else 1


if __name__ == "__main__":
   sys.exit(main())

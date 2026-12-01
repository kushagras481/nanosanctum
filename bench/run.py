import argparse
import json
import shlex
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import serve

HERE = Path(__file__).resolve().parent
MEMINFO = Path("/proc/meminfo")
VMSTAT = Path("/proc/vmstat")
OOM_ADJ = Path("/proc/self/oom_score_adj")
PERIOD_S = 0.05
READY_S = 300
STOP_S = 30


def read_kv(path):
   with open(path) as f:
      return {k.rstrip(":"): int(v) for k, v, *_ in map(str.split, f)}


def n_drops(vm):
   return vm["drop_pagecache"] + vm["drop_slab"]


def why_stop(min_free_mib, want_drops):
   if not MEMINFO.exists():
      return "no /proc/meminfo" if min_free_mib > 0 or want_drops >= 0 else ""
   if read_kv(MEMINFO)["MemFree"] < min_free_mib * 1024:
      return f"MemFree below {min_free_mib} MiB"
   if want_drops >= 0 and n_drops(read_kv(VMSTAT)) != want_drops:
      return f"cache-clear count is not {want_drops}"
   return ""


class monitor:
   def __init__(self, floor_mib, procs):
      self.floor = floor_mib * 1024
      self.procs = procs
      self.low = False
      self.on = MEMINFO.exists()
      self.done = threading.Event()
      self.thread = threading.Thread(target=self.loop, daemon=True)

   def __enter__(self):
      if self.on:
         self.beg = read_kv(MEMINFO)
         self.vm = read_kv(VMSTAT)
         self.mins = dict(self.beg)
         self.thread.start()
      return self

   def __exit__(self, *_):
      if self.on:
         self.done.set()
         self.thread.join()

   def loop(self):
      while not self.done.wait(PERIOD_S):
         now = read_kv(MEMINFO)
         for k in ("MemAvailable", "MemFree", "SwapFree"):
            self.mins[k] = min(self.mins[k], now[k])
         if now["MemAvailable"] < self.floor:
            self.low = True
            for p in list(self.procs):
               p.kill()

   def stats(self):
      if not self.on:
         return {}
      vm = read_kv(VMSTAT)
      total = self.beg["MemTotal"]
      return {
         "base_used": (total - self.beg["MemAvailable"]) * 1024,
         "base_free": self.beg["MemFree"] * 1024,
         "base_cache": self.beg["Cached"] * 1024,
         "peak_used": (total - self.mins["MemAvailable"]) * 1024,
         "min_free": self.mins["MemFree"] * 1024,
         "swap_grow": (self.beg["SwapFree"] - self.mins["SwapFree"]) * 1024,
         "swap_in": vm["pswpin"] - self.vm["pswpin"],
         "swap_out": vm["pswpout"] - self.vm["pswpout"],
         "base_drops": n_drops(self.vm),
         "end_drops": n_drops(vm),
      }


def start(procs, cmd, out, err):
   p = subprocess.Popen([str(c) for c in cmd], stdout=out, stderr=err)
   procs.append(p)
   return p


def stop(procs):
   for p in reversed(procs):
      if p.poll() is None:
         p.terminate()
         try:
            p.wait(STOP_S)
         except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def free_port():
   with socket.socket() as s:
      s.bind(("127.0.0.1", 0))
      return s.getsockname()[1]


def ready(port, srv):
   end = time.monotonic() + READY_S
   while time.monotonic() < end and srv.poll() is None:
      try:
         with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
            return True
      except (urllib.error.URLError, OSError):
         time.sleep(0.5)
   return False


def max_cells(w):
   big = 0
   for turns in w.turns:
      n = len(w.sys)
      for _, n_gen, msg in turns:
         n += len(msg) + n_gen
         big = max(big, n - 1)
   return big


def ns_job(a, wl, n_hold, extra=()):
   fit = [a.limit_mb, a.reserve_mb] if a.limit_mb else []
   return {
      "cmd": [a.ns_bench, a.model, wl, a.n_ctx, a.n_batch, a.n_prefill, n_hold, *fit, *extra],
      "client": None,
   }


def retry_args(a):
   return [] if a.retries is None else ["--retries", a.retries]


def stream_client(a, wl, api, extra=()):
   return [sys.executable, HERE / "stream.py", wl, "--api", api, *extra, *retry_args(a)]


def ns_st_job(a, wl, n_slots, n_hold, extra=()):
   fit = ["--limit-mb", a.limit_mb, "--reserve-mb", a.reserve_mb] if a.limit_mb else []
   return {
      "cmd": [a.ns_server, a.model, "--ctx", a.n_ctx, "--slots", n_slots, "--batch", a.n_batch,
              "--prefill", a.n_prefill, "--hold", n_hold, *fit, *extra],
      "client": stream_client(a, wl, "ns"),
   }


def srv_job(a, wl, n_slots, extra, client=()):
   cmd = [a.server, "-m", a.model, "--host", "127.0.0.1", "--offline", "-fit", "off",
          "-ngl", 99, "-c", a.n_ctx, "-b", a.n_batch, "-np", n_slots, "-kvu",
          "-t", 4, *shlex.split(a.srv_args), *extra]
   return {"cmd": cmd,
           "client": [sys.executable, HERE / "serve.py", wl, *client, *retry_args(a)]}


def srv_st_job(a, wl, n_slots, extra, client=()):
   return {**srv_job(a, wl, n_slots, extra), "client": stream_client(a, wl, "llama", client)}


def all_jobs(a, wl):
   w = serve.load(wl)
   n = len(w.turns)
   n_fit = max(1, min(n, a.n_ctx // max_cells(w)))
   return {
      "ns_off": ns_job(a, wl, 0),
      "ns_on": ns_job(a, wl, a.n_hold),
      "ns_nojoin": ns_job(a, wl, a.n_hold, ["--no-join"]),
      "srv_off": srv_job(a, wl, n, ["-cram", 0], ["--no-reuse"]),
      "srv_slot": srv_job(a, wl, n, ["-cram", 0]),
      "srv_ram": srv_job(a, wl, n, []),
      "srv_slot_fit": srv_job(a, wl, n_fit, ["-cram", 0]),
      "srv_ram_fit": srv_job(a, wl, n_fit, []),
      "ns_off_st": ns_st_job(a, wl, n, 0),
      "ns_on_st": ns_st_job(a, wl, n, a.n_hold),
      "ns_nojoin_st": ns_st_job(a, wl, n, a.n_hold, ["--no-join"]),
      "srv_off_st": srv_st_job(a, wl, n, ["-cram", 0], ["--no-reuse"]),
      "srv_slot_st": srv_st_job(a, wl, n, ["-cram", 0]),
      "srv_ram_st": srv_st_job(a, wl, n, []),
      "srv_slot_fit_st": srv_st_job(a, wl, n_fit, ["-cram", 0]),
      "srv_ram_fit_st": srv_st_job(a, wl, n_fit, []),
   }


def run_job(job, stem, procs, limit):
   with open(f"{stem}.csv", "w") as out, open(f"{stem}.err", "w") as err:
      if job["client"] is None:
         return start(procs, job["cmd"], out, err).wait(limit)
      port = free_port()
      srv = start(procs, [*job["cmd"], "--port", port], err, err)
      if not ready(port, srv):
         return -1
      return start(procs, [*job["client"], "--port", port], out, err).wait(limit)


def measure(name, job, rep, a):
   procs = []
   srv_rc = end_rc = None
   with monitor(a.floor_mib, procs) as mon:
      beg = time.monotonic()
      try:
         rc = run_job(job, a.out / f"{name}_{rep}", procs, a.timeout)
      except subprocess.TimeoutExpired:
         rc = "timeout"
      finally:
         if job["client"] and procs:
            srv_rc = procs[0].poll()
         stop(procs)
         if job["client"] and procs:
            end_rc = procs[0].returncode
      secs = time.monotonic() - beg
   cmd = [str(c) for c in job["cmd"]]
   return {"case": name, "rep": rep, "rc": rc, "srv_rc": srv_rc, "end_rc": end_rc,
           "low_mem": mon.low, "secs": round(secs, 1), "cmd": cmd, **mon.stats()}


def main():
   p = argparse.ArgumentParser()
   p.add_argument("--model", required=True)
   p.add_argument("--workload", required=True, nargs="+")
   p.add_argument("--out", type=Path, required=True)
   p.add_argument("--ns-bench", default="build/ns_bench")
   p.add_argument("--ns-server", default="build/ns_server")
   p.add_argument("--server", default="build-server/bin/llama-server")
   p.add_argument("--srv-args", default="")
   p.add_argument("--cases", default="ns_off,ns_on,srv_off,srv_slot,srv_ram")
   p.add_argument("--reps", type=int, default=3)
   p.add_argument("--n-ctx", type=int, default=16384)
   p.add_argument("--n-batch", type=int, default=512)
   p.add_argument("--n-prefill", type=int, default=128)
   p.add_argument("--n-hold", type=int, default=128)
   p.add_argument("--retries", type=int)
   p.add_argument("--limit-mb", type=int, default=0)
   p.add_argument("--reserve-mb", type=int, default=0)
   p.add_argument("--floor-mib", type=int, default=250)
   p.add_argument("--min-free-mib", type=int, default=0)
   p.add_argument("--want-drops", type=int, default=-1)
   p.add_argument("--settle", type=float, default=5)
   p.add_argument("--timeout", type=float, default=1800)
   a = p.parse_args()

   all_wl = [(wl, all_jobs(a, wl)) for wl in a.workload]
   names = a.cases.split(",")
   known = all_wl[0][1]
   if not set(names) <= set(known):
      p.error(f"cases must be from {','.join(known)}")
   a.out.mkdir(parents=True)
   if OOM_ADJ.exists():
      OOM_ADJ.write_text("1000")

   skip = set()
   n_bad = 0
   with open(a.out / "runs.jsonl", "w") as log:
      for rep in range(a.reps):
         wl, jobs = all_wl[rep % len(all_wl)]
         k = rep % len(names)
         for name in names[k:] + names[:k]:
            if name in skip:
               continue
            why = why_stop(a.min_free_mib, a.want_drops)
            if why:
               print(f"stopped before {name} rep {rep}: {why}", file=sys.stderr)
               return 1
            rec = {"workload": wl, **measure(name, jobs[name], rep, a)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print({k: v for k, v in rec.items() if k != "cmd"}, flush=True)
            if a.want_drops >= 0 and rec["end_drops"] != a.want_drops:
               print(f"stopped after {name} rep {rep}: cache-clear count is not "
                     f"{a.want_drops}", file=sys.stderr)
               return 1
            n_bad += rec["rc"] != 0
            if rec["low_mem"]:
               skip.add(name)
            time.sleep(a.settle)
   return 1 if n_bad else 0


if __name__ == "__main__":
   sys.exit(main())

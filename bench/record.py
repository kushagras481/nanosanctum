import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import run

HERE = Path(__file__).resolve().parent
AGENTS = HERE.parent / "agents" / "agents.py"
TASKS = HERE.parent / "agents" / "tasks.json"


def go(a, cmd, procs):
   port = run.free_port()
   with open(a.out / "server.err", "w") as err:
      srv = run.start(procs, [*cmd, "--port", port], err, err)
   if not run.ready(port, srv):
      return -1
   ags = [sys.executable, "-B", AGENTS, "--port", port, "--set", a.set, "--tasks", a.tasks,
          "--out", a.out / "trace.jsonl"]
   with open(a.out / "agents.out", "w") as out, open(a.out / "agents.err", "w") as err:
      return run.start(procs, ags, out, err).wait(a.timeout)


def record(a, n_agents):
   cmd = run.ns_st_job(a, "", n_agents, a.n_hold)["cmd"]
   procs = []
   srv_rc = end_rc = None
   with run.monitor(a.floor_mib, procs) as mon:
      beg = time.monotonic()
      try:
         rc = go(a, cmd, procs)
      except subprocess.TimeoutExpired:
         rc = "timeout"
      finally:
         if procs:
            srv_rc = procs[0].poll()
         run.stop(procs)
         if procs:
            end_rc = procs[0].returncode
      secs = time.monotonic() - beg
   return {"set": a.set, "rc": rc, "srv_rc": srv_rc, "end_rc": end_rc, "low_mem": mon.low,
           "secs": round(secs, 1), "cmd": [str(c) for c in cmd], **mon.stats()}


def main(argv=None):
   p = argparse.ArgumentParser()
   p.add_argument("--model", required=True)
   p.add_argument("--set", type=int, required=True)
   p.add_argument("--out", type=Path, required=True)
   p.add_argument("--tasks", type=Path, default=TASKS)
   p.add_argument("--ns-server", default="build/ns_server")
   p.add_argument("--n-ctx", type=int, default=16384)
   p.add_argument("--n-batch", type=int, default=512)
   p.add_argument("--n-prefill", type=int, default=256)
   p.add_argument("--n-hold", type=int, default=128)
   p.add_argument("--limit-mb", type=int, default=0)
   p.add_argument("--reserve-mb", type=int, default=0)
   p.add_argument("--floor-mib", type=int, default=250)
   p.add_argument("--min-free-mib", type=int, default=0)
   p.add_argument("--want-drops", type=int, default=-1)
   p.add_argument("--timeout", type=float, default=3600)
   p.set_defaults(retries=None)
   a = p.parse_args(argv)
   sets = json.loads(a.tasks.read_text())["sets"]
   if not 0 <= a.set < len(sets):
      p.error(f"--set must be from 0 to {len(sets) - 1}")
   why = run.why_stop(a.min_free_mib, a.want_drops)
   if why:
      print(f"not started: {why}", file=sys.stderr)
      return 1
   a.out.mkdir(parents=True)
   if run.OOM_ADJ.exists():
      run.OOM_ADJ.write_text("1000")
   rec = record(a, len(sets[a.set]))
   (a.out / "record.json").write_text(json.dumps(rec, indent=3) + "\n")
   print(json.dumps({k: v for k, v in rec.items() if k != "cmd"}))
   bad = rec["rc"] != 0 or rec["low_mem"]
   if a.want_drops >= 0 and rec.get("end_drops") != a.want_drops:
      print(f"the cache-clear count is not {a.want_drops}", file=sys.stderr)
      bad = True
   return 1 if bad else 0


if __name__ == "__main__":
   sys.exit(main())

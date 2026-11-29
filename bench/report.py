import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

BUDGET = 7_000_000_000
MIB = 1024 * 1024


def pct(vals, q):
   vals = sorted(vals)
   return vals[max(0, math.ceil(q * len(vals)) - 1)]


def mean(vals):
   return sum(vals) / len(vals)


def load(path):
   with open(path) as f:
      lines = f.read().splitlines()
   rows = list(csv.DictReader(line for line in lines if not line.startswith("#")))
   info = dict(line[2:].split("=", 1) for line in lines if line.startswith("# "))
   return rows, {k: float(v) for k, v in info.items()}


def verdict(recs):
   if any("peak_used" not in r for r in recs):
      return "n/a"
   if any(r["peak_used"] > BUDGET for r in recs):
      return "over"
   if any(r["swap_out"] > 0 or r["swap_grow"] > 0 for r in recs):
      return "swapped"
   return "ok"


def summarize(root, recs):
   good = [r for r in recs if r["rc"] == 0 and not r["low_mem"]]
   out = {"ok": f"{len(good)}/{len(recs)}", "mem": verdict(recs)}
   if all("peak_used" in r for r in recs):
      out["peak_mib"] = f"{max(r['peak_used'] for r in recs) / MIB:.0f}"
      out["swap_out"] = str(max(r["swap_out"] for r in recs))
   if not good:
      return out
   data = [load(root / f"{r['case']}_{r['rep']}.csv") for r in good]
   rows = [row for rs, _ in data for row in rs]
   ttft = [float(r["ttft_ms"]) for r in rows]
   first = [float(r["ttft_ms"]) for r in rows if r["turn"] == "0"]
   later = [float(r["ttft_ms"]) for r in rows if r["turn"] != "0"]
   rate = [1000 * sum(int(r["n_gen"]) for r in rs) / info["wall_ms"] for rs, info in data]
   out["ttft_mean"] = f"{mean(ttft):.0f}"
   out["p50"] = f"{pct(ttft, 0.5):.0f}"
   out["p95"] = f"{pct(ttft, 0.95):.0f}"
   out["turn0"] = f"{mean(first):.0f}"
   out["later"] = f"{mean(later):.0f}" if later else "-"
   out["tok_s"] = f"{mean(rate):.1f}"
   out["tok_s_range"] = f"{min(rate):.1f}-{max(rate):.1f}"
   out["hit"] = f"{mean([info.get('hit', 0) for _, info in data]):.0f}"
   return out


def main():
   p = argparse.ArgumentParser()
   p.add_argument("dir", type=Path)
   a = p.parse_args()
   cases = defaultdict(list)
   with open(a.dir / "runs.jsonl") as f:
      for line in f:
         rec = json.loads(line)
         cases[rec["case"]].append(rec)
   table = {name: summarize(a.dir, recs) for name, recs in cases.items()}
   cols = list(dict.fromkeys(c for row in table.values() for c in row))
   print("| case |", " | ".join(cols), "|")
   print("|---" * (len(cols) + 1) + "|")
   for name, row in table.items():
      print(f"| {name} |", " | ".join(row.get(c, "-") for c in cols), "|")


if __name__ == "__main__":
   main()

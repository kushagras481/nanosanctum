import sys
from pathlib import Path

from ledger import budget, money, report, store

USAGE = "usage: python -m ledger.cli FILE [summary|months|budget LIMITS MONTH]"


def main(argv):
   if len(argv) < 2:
      print(USAGE, file=sys.stderr)
      return 2
   entries, errs = store.load(argv[1])
   for n, why in errs:
      print(f"{argv[1]}:{n}: {why}", file=sys.stderr)
   cmd = argv[2] if len(argv) > 2 else "summary"
   if cmd == "summary":
      print(report.summary(entries))
   elif cmd == "months":
      for month, cents in report.by_month(entries).items():
         print(f"{month} {money.fmt(cents):>10}")
   elif cmd == "budget" and len(argv) == 5:
      lims = budget.parse_limits(Path(argv[3]).read_text().splitlines())
      for tag, cents in budget.over(entries, lims, argv[4]):
         print(f"over on {tag} by {money.fmt(cents)}")
   else:
      print(USAGE, file=sys.stderr)
      return 2
   return 1 if errs else 0


if __name__ == "__main__":
   sys.exit(main(sys.argv))

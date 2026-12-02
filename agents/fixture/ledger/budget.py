from ledger import money
from ledger.report import by_tag


def parse_limits(lines):
   lims = {}
   for n, line in enumerate(lines, 1):
      line = line.strip()
      if not line or line.startswith(";"):
         continue
      tag, eq, amt = line.partition("=")
      if not eq or not tag.strip():
         raise ValueError(f"line {n}: want tag = amount")
      lims[tag.strip().lower()] = money.parse(amt)
   return lims


def spent(entries, month):
   return {t: -c for t, c in by_tag(e for e in entries if e.month == month).items() if c < 0}


def over(entries, lims, month):
   used = spent(entries, month)
   out = []
   for tag, lim in sorted(lims.items()):
      if used.get(tag, 0) > lim:
         out.append((tag, used[tag] - lim))
   return out


def left(entries, lims, month):
   used = spent(entries, month)
   return {tag: max(0, lim - used.get(tag, 0)) for tag, lim in lims.items()}

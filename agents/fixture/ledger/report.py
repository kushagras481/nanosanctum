from collections import defaultdict

from ledger import money

UNTAGGED = "untagged"


def by_tag(entries):
   tot = defaultdict(int)
   for e in entries:
      for t in e.tags or (UNTAGGED,):
         tot[t] += e.cents
   return dict(tot)


def by_month(entries):
   tot = defaultdict(int)
   for e in entries:
      tot[e.month] += e.cents
   return dict(sorted(tot.items()))


def balance(entries, start=0):
   acc = start
   out = []
   for e in sorted(entries, key=lambda e: e.date):
      acc += e.cents
      out.append((e.date, acc))
   return out


def top_tags(entries, n=3):
   spent = {t: -c for t, c in by_tag(entries).items() if c < 0}
   return sorted(spent.items(), key=lambda kv: kv[1])[:n]


def summary(entries):
   inc = sum(e.cents for e in entries if not e.spend)
   out = sum(-e.cents for e in entries if e.spend)
   lines = [f"income  {money.fmt(inc):>10}", f"spent   {money.fmt(out):>10}",
            f"net     {money.fmt(inc - out):>10}"]
   for tag, cents in top_tags(entries):
      lines.append(f"  {tag:<12}{money.fmt(cents):>10}")
   return "\n".join(lines)

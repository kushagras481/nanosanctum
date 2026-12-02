from dataclasses import dataclass

from ledger import money

DAYS = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


@dataclass(frozen=True)
class entry:
   date: str
   memo: str
   cents: int
   tags: tuple = ()

   @property
   def month(self):
      return self.date[:7]

   @property
   def spend(self):
      return self.cents < 0


def check_date(date):
   parts = date.split("-")
   if len(parts) != 3 or [len(p) for p in parts] != [4, 2, 2]:
      raise ValueError(f"dates look like 2024-03-02, not {date}")
   y, m, d = map(int, parts)
   if not 1 <= m <= 12:
      raise ValueError(f"bad month in {date}")
   leap = y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)
   n_days = 28 if m == 2 and not leap else DAYS[m - 1]
   if not 1 <= d <= n_days:
      raise ValueError(f"bad day in {date}")


def parse_line(line):
   parts = line.split()
   if not parts:
      raise ValueError("empty line")
   date = parts[0]
   check_date(date)
   tags = tuple(p[1:].lower() for p in parts[1:] if p.startswith("#") and len(p) > 1)
   rest = [p for p in parts[1:] if not p.startswith("#")]
   if len(rest) < 2:
      raise ValueError(f"need a memo and an amount: {line!r}")
   return entry(date, " ".join(rest[:-1]), money.parse(rest[-1]), tags)


def to_line(e):
   tags = "".join(f" #{t}" for t in e.tags)
   return f"{e.date} {e.memo} {money.fmt(e.cents)}{tags}"

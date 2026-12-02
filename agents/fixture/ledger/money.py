def parse(txt):
   txt = txt.strip().replace(",", "")
   if not txt:
      raise ValueError("empty amount")
   whole, dot, frac = txt.partition(".")
   if dot and not frac:
      raise ValueError(f"no digits after the point: {txt}")
   if len(frac) > 2:
      raise ValueError(f"too many decimals: {txt}")
   if not frac.isdigit() and frac:
      raise ValueError(f"bad cents: {txt}")
   units = int(whole) if whole not in ("", "-", "+") else 0
   cents = int(frac.ljust(2, "0")) if frac else 0
   sign = -1 if units < 0 else 1
   return units * 100 + sign * cents


def fmt(cents):
   sign = "-" if cents < 0 else ""
   cents = abs(cents)
   return f"{sign}{cents // 100}.{cents % 100:02d}"


def split(cents, n):
   if n < 1:
      raise ValueError("n must be at least 1")
   base, extra = divmod(cents, n)
   return [base + (1 if i < extra else 0) for i in range(n)]

from pathlib import Path

from ledger.entry import parse_line


def read(lines):
   out = []
   errs = []
   for n, line in enumerate(lines, 1):
      line = line.strip()
      if not line or line.startswith(";"):
         continue
      try:
         out.append(parse_line(line))
      except ValueError as e:
         errs.append((n, str(e)))
   return out, errs


def load(path):
   return read(Path(path).read_text().splitlines())


def between(entries, beg, end):
   return [e for e in entries if beg <= e.date <= end]


def with_tag(entries, tag):
   return [e for e in entries if tag.lower() in e.tags]

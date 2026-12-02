import inspect
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "fixture"
CAP = 1200
CUT = f"\n[cut at {CAP} bytes]"
TEST_S = 30


class tool_error(ValueError):
   pass


def spec(name, desc, props, need=()):
   params = {"type": "object", "properties": props, "required": list(need)}
   return {"type": "function", "function": {"name": name, "description": desc,
                                            "parameters": params}}


def arg(kind, desc):
   return {"type": kind, "description": desc}


SPECS = [
   spec("list_files", "List every file under a folder of the project.",
        {"path": arg("string", "Folder relative to the project root. Defaults to the root.")}),
   spec("read_file", "Read a file of the project, with line numbers.",
        {"path": arg("string", "File relative to the project root."),
         "start": arg("integer", "First line to read. Defaults to 1."),
         "end": arg("integer", "Last line to read. Defaults to the end of the file.")},
        ["path"]),
   spec("search", "Find lines that contain some exact text.",
        {"text": arg("string", "Text to look for. Case matters."),
         "path": arg("string", "File or folder to search. Defaults to the whole project.")},
        ["text"]),
   spec("run_tests", "Run the project's unit tests and show the result.", {}),
]


def within(p):
   root = ROOT.resolve()
   return p == root or root in p.parents


def inside(path):
   if not isinstance(path, str):
      raise tool_error("path must be a string")
   p = (ROOT.resolve() / path).resolve()
   if not within(p):
      raise tool_error(f"{path} is outside the project")
   if not p.exists() or hidden(p):
      raise tool_error(f"{path} does not exist")
   return p


def hidden(p):
   parts = p.relative_to(ROOT.resolve()).parts
   return any(x.startswith(".") or x == "__pycache__" for x in parts)


def rel(p):
   return p.relative_to(ROOT.resolve()).as_posix()


def files(d):
   return sorted(p for p in d.rglob("*")
                 if p.is_file() and not hidden(p) and within(p.resolve()))


def slurp(p):
   return p.read_text(encoding="utf-8", errors="replace")


def as_int(v, name):
   if isinstance(v, str) and v.strip().isdigit():
      return int(v)
   if isinstance(v, bool) or not isinstance(v, int):
      raise tool_error(f"{name} must be a whole number")
   return v


def list_files(path="."):
   d = inside(path)
   if not d.is_dir():
      raise tool_error(f"{path} is not a folder")
   return "\n".join(rel(p) for p in files(d)) or "(no files)"


def read_file(path, start=1, end=None):
   p = inside(path)
   if not p.is_file():
      raise tool_error(f"{path} is not a file")
   lines = slurp(p).splitlines()
   beg = as_int(start, "start")
   end = max(beg, len(lines)) if end is None else as_int(end, "end")
   if beg < 1 or end < beg:
      raise tool_error("start must be at least 1 and end at least start")
   out = [f"{i}: {lines[i - 1]}" for i in range(beg, min(end, len(lines)) + 1)]
   return "\n".join(out) or f"(the file has {len(lines)} lines)"


def search(text, path="."):
   if not isinstance(text, str) or not text:
      raise tool_error("text must be a non-empty string")
   d = inside(path)
   hits = []
   for p in [d] if d.is_file() else files(d):
      for i, line in enumerate(slurp(p).splitlines(), 1):
         if text in line:
            hits.append(f"{rel(p)}:{i}: {line.strip()}")
   return "\n".join(hits) or f"no lines contain {text!r}"


def run_tests():
   cmd = [sys.executable, "-X", "no_debug_ranges", "-m", "unittest", "discover", "-s", "tests"]
   env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
   try:
      r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True,
                         timeout=TEST_S)
   except subprocess.TimeoutExpired:
      raise tool_error(f"the tests took longer than {TEST_S} s") from None
   out = (r.stdout + r.stderr).replace(str(ROOT.resolve()) + os.sep, "")
   return re.sub(r"(Ran \d+ tests?) in [\d.]+s", r"\1", out).strip()


FNS = {"list_files": list_files, "read_file": read_file, "search": search,
       "run_tests": run_tests}


def cap(txt):
   raw = txt.encode()
   if len(raw) <= CAP:
      return txt
   return raw[:CAP - len(CUT.encode())].decode(errors="ignore") + CUT


def call(name, params):
   fn = FNS.get(name)
   if fn is None:
      raise tool_error(f"there is no tool {name!r}; the tools are {', '.join(FNS)}")
   if not isinstance(params, dict):
      raise tool_error("parameters must be an object")
   try:
      inspect.signature(fn).bind(**params)
   except TypeError:
      want = ", ".join(inspect.signature(fn).parameters)
      raise tool_error(f"{name} takes {want or 'no parameters'}") from None
   try:
      return cap(fn(**params))
   except tool_error:
      raise
   except (OSError, ValueError) as e:
      raise tool_error(str(e)) from None

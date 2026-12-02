import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agents"))
import tools
from tools import call, tool_error

FIXTURE = tools.ROOT


class tmp_root(unittest.TestCase):
   def setUp(self):
      self.tmp = tempfile.TemporaryDirectory()
      base = Path(self.tmp.name)
      self.root = base / "proj"
      (self.root / "pkg" / "__pycache__").mkdir(parents=True)
      (self.root / ".git").mkdir()
      (self.root / "pkg" / "a.py").write_text("def f():\n   return 1\n\nx = f()\n")
      (self.root / "pkg" / "__pycache__" / "a.pyc").write_text("junk")
      (self.root / ".git" / "HEAD").write_text("ref")
      (self.root / ".env").write_text("SECRET=1")
      (self.root / "notes.txt").write_text("café f()\n")
      (base / "outside.txt").write_text("secret")
      (base / "proj2").mkdir()
      (base / "proj2" / "f.txt").write_text("secret")
      os.symlink(base / "outside.txt", self.root / "link.txt")
      os.symlink(base, self.root / "up")
      patch = mock.patch.object(tools, "ROOT", self.root)
      patch.start()
      self.addCleanup(patch.stop)
      self.addCleanup(self.tmp.cleanup)


class test_paths(tmp_root):
   def test_list(self):
      self.assertEqual(call("list_files", {}).splitlines(),
                       ["notes.txt", "pkg/a.py"])
      self.assertEqual(call("list_files", {"path": "pkg"}), "pkg/a.py")

   def test_outside(self):
      for path in ["..", "../outside.txt", "/etc", "link.txt", "up/outside.txt", "pkg/../..",
                   "../proj2/f.txt", "../proj2"]:
         with self.assertRaisesRegex(tool_error, "outside the project", msg=path):
            call("read_file", {"path": path})
         with self.assertRaisesRegex(tool_error, "outside the project", msg=path):
            call("list_files", {"path": path})

   def test_hidden(self):
      for path in [".env", ".git/HEAD", "pkg/__pycache__/a.pyc", "nope.py"]:
         with self.assertRaises(tool_error, msg=path):
            call("read_file", {"path": path})
      self.assertEqual(call("search", {"text": "SECRET"}), "no lines contain 'SECRET'")
      self.assertEqual(call("search", {"text": "secret"}), "no lines contain 'secret'")

   def test_bad_path(self):
      for path in [3, None, ["pkg"], "a\0b"]:
         with self.assertRaises(tool_error, msg=repr(path)):
            call("read_file", {"path": path})
      with self.assertRaises(tool_error):
         call("list_files", {"path": "pkg/a.py"})
      with self.assertRaisesRegex(tool_error, "is not a file"):
         call("read_file", {"path": "pkg"})


class test_read(tmp_root):
   def test_all(self):
      self.assertEqual(call("read_file", {"path": "pkg/a.py"}),
                       "1: def f():\n2:    return 1\n3: \n4: x = f()")

   def test_range(self):
      self.assertEqual(call("read_file", {"path": "pkg/a.py", "start": 2, "end": 2}),
                       "2:    return 1")
      self.assertEqual(call("read_file", {"path": "pkg/a.py", "start": "3", "end": 99}),
                       "3: \n4: x = f()")
      self.assertEqual(call("read_file", {"path": "pkg/a.py", "start": 9}),
                       "(the file has 4 lines)")

   def test_bad_range(self):
      for start, end in [(0, 2), (3, 2), (-1, None), (1.5, None), (True, None), ("x", None)]:
         with self.assertRaises(tool_error, msg=(start, end)):
            call("read_file", {"path": "pkg/a.py", "start": start, "end": end})


class test_search(tmp_root):
   def test_hits(self):
      self.assertEqual(call("search", {"text": "f()"}).splitlines(),
                       ["notes.txt:1: café f()", "pkg/a.py:1: def f():",
                        "pkg/a.py:4: x = f()"])
      self.assertEqual(call("search", {"text": "f()", "path": "pkg/a.py"}).count("\n"), 1)

   def test_case_and_misses(self):
      self.assertEqual(call("search", {"text": "DEF"}), "no lines contain 'DEF'")
      with self.assertRaises(tool_error):
         call("search", {"text": ""})
      with self.assertRaises(tool_error):
         call("search", {"text": 5})


class test_calls(tmp_root):
   def test_bad_calls(self):
      for name, params in [("rm", {}), ("read_file", []), ("read_file", {}),
                           ("read_file", {"file": "pkg/a.py"}), ("run_tests", {"x": 1}),
                           ("search", {"query": "f"})]:
         with self.assertRaises(tool_error, msg=name):
            call(name, params)

   def test_errors_named(self):
      with self.assertRaisesRegex(tool_error, "must be an object"):
         call("read_file", ["pkg/a.py"])
      with self.assertRaisesRegex(tool_error, "takes path, start, end"):
         call("read_file", {"file": "x"})
      with self.assertRaisesRegex(tool_error, "takes no parameters"):
         call("run_tests", {"x": 1})

   def test_cap(self):
      (self.root / "big.txt").write_text("é" * 2000)
      out = call("read_file", {"path": "big.txt"})
      self.assertLessEqual(len(out.encode()), tools.CAP)
      self.assertTrue(out.endswith(tools.CUT))
      self.assertGreater(len(out.encode()), tools.CAP - 4)
      self.assertEqual(tools.cap("x" * tools.CAP), "x" * tools.CAP)
      self.assertTrue(tools.cap("x" * (tools.CAP + 1)).endswith(tools.CUT))

   def test_timeout(self):
      (self.root / "tests").mkdir()
      (self.root / "tests" / "test_slow.py").write_text(
         "import time, unittest\nclass t(unittest.TestCase):\n"
         "   def test_x(self):\n      time.sleep(30)\n")
      with mock.patch.object(tools, "TEST_S", 0.5):
         with self.assertRaisesRegex(tool_error, "longer than"):
            call("run_tests", {})

   def test_specs(self):
      self.assertEqual([s["function"]["name"] for s in tools.SPECS], list(tools.FNS))
      for s in tools.SPECS:
         f = s["function"]
         names = list(tools.inspect.signature(tools.FNS[f["name"]]).parameters)
         self.assertEqual(list(f["parameters"]["properties"]), names)


class test_fixture(unittest.TestCase):
   def test_run_tests(self):
      before = sorted(FIXTURE.rglob("*"))
      out = call("run_tests", {})
      self.assertEqual(sorted(FIXTURE.rglob("*")), before)
      self.assertIn("FAILED (failures=2)", out)
      self.assertIn("Ran 23 tests\n", out)
      self.assertIn("test_small_negative", out)
      self.assertNotIn(str(FIXTURE), out)
      self.assertNotIn("^^^", out)
      self.assertLessEqual(len(out.encode()), tools.CAP)

   def test_list(self):
      out = call("list_files", {}).splitlines()
      self.assertIn("ledger/money.py", out)
      self.assertIn("tests/test_money.py", out)
      self.assertFalse([p for p in out if "__pycache__" in p])


if __name__ == "__main__":
   unittest.main()

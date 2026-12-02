import unittest

from ledger import money


class test_parse(unittest.TestCase):
   def test_whole(self):
      self.assertEqual(money.parse("12"), 1200)

   def test_cents(self):
      self.assertEqual(money.parse("12.5"), 1250)
      self.assertEqual(money.parse("12.05"), 1205)

   def test_negative(self):
      self.assertEqual(money.parse("-3.25"), -325)

   def test_small_negative(self):
      self.assertEqual(money.parse("-0.50"), -50)

   def test_commas(self):
      self.assertEqual(money.parse("1,450.00"), 145000)

   def test_bad(self):
      for txt in ["", "1.234", "1.", "1.x", "abc"]:
         with self.assertRaises(ValueError):
            money.parse(txt)


class test_fmt(unittest.TestCase):
   def test_fmt(self):
      self.assertEqual(money.fmt(1205), "12.05")
      self.assertEqual(money.fmt(-5), "-0.05")
      self.assertEqual(money.fmt(0), "0.00")

   def test_split(self):
      self.assertEqual(money.split(1000, 3), [334, 333, 333])
      self.assertEqual(sum(money.split(-1001, 4)), -1001)


if __name__ == "__main__":
   unittest.main()

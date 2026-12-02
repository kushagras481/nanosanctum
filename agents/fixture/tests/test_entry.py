import unittest

from ledger.entry import check_date, entry, parse_line, to_line


class test_entry(unittest.TestCase):
   def test_parse(self):
      e = parse_line("2024-03-02 rent -1450.00 #home")
      self.assertEqual(e, entry("2024-03-02", "rent", -145000, ("home",)))

   def test_tags_anywhere(self):
      e = parse_line("2024-03-02 #Food corner shop #home -4.20")
      self.assertEqual(e.memo, "corner shop")
      self.assertEqual(e.tags, ("food", "home"))

   def test_month(self):
      self.assertEqual(parse_line("2024-03-02 x 1").month, "2024-03")

   def test_dates(self):
      check_date("2024-02-29")
      for bad in ["2023-02-29", "2024-13-01", "2024-04-31", "24-01-01", "2024/01/01"]:
         with self.assertRaises(ValueError):
            check_date(bad)

   def test_missing(self):
      with self.assertRaises(ValueError):
         parse_line("2024-03-02 -4.20")

   def test_round_trip(self):
      line = "2024-01-05 groceries -84.20 #food #home"
      self.assertEqual(to_line(parse_line(line)), line)


if __name__ == "__main__":
   unittest.main()

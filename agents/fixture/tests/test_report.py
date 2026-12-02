import unittest

from ledger import report
from ledger.entry import parse_line

LINES = [
   "2024-01-01 pay 100.00 #work",
   "2024-01-02 lunch -10.00 #food",
   "2024-01-03 film -25.00 #fun",
   "2024-02-01 dinner -30.00 #food #fun",
   "2024-02-02 gift -5.00",
]


class test_report(unittest.TestCase):
   def setUp(self):
      self.es = [parse_line(x) for x in LINES]

   def test_by_tag(self):
      tot = report.by_tag(self.es)
      self.assertEqual(tot["food"], -4000)
      self.assertEqual(tot["fun"], -5500)
      self.assertEqual(tot[report.UNTAGGED], -500)

   def test_by_month(self):
      self.assertEqual(report.by_month(self.es), {"2024-01": 6500, "2024-02": -3500})

   def test_balance(self):
      self.assertEqual(report.balance(self.es)[-1], ("2024-02-02", 3000))

   def test_top_tags(self):
      self.assertEqual(report.top_tags(self.es, 2), [("fun", 5500), ("food", 4000)])


if __name__ == "__main__":
   unittest.main()

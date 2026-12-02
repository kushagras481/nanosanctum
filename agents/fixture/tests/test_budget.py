import unittest

from ledger import budget
from ledger.entry import parse_line


class test_budget(unittest.TestCase):
   def setUp(self):
      self.es = [parse_line(x) for x in ["2024-01-02 lunch -60.00 #food",
                                         "2024-01-09 dinner -50.00 #food #fun",
                                         "2024-02-01 lunch -90.00 #food"]]
      self.lims = budget.parse_limits(["; limits", "food = 100", "fun=50.00", ""])

   def test_limits(self):
      self.assertEqual(self.lims, {"food": 10000, "fun": 5000})
      with self.assertRaises(ValueError):
         budget.parse_limits(["food 100"])

   def test_over(self):
      self.assertEqual(budget.over(self.es, self.lims, "2024-01"), [("food", 1000)])
      self.assertEqual(budget.over(self.es, self.lims, "2024-02"), [])

   def test_left(self):
      self.assertEqual(budget.left(self.es, self.lims, "2024-02"), {"food": 1000, "fun": 5000})


if __name__ == "__main__":
   unittest.main()

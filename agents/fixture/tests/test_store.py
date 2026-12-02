import unittest

from ledger import store


class test_store(unittest.TestCase):
   def test_read(self):
      es, errs = store.read(["; note", "", "2024-01-02 tea -2.00 #food", "bad line"])
      self.assertEqual(len(es), 1)
      self.assertEqual(errs[0][0], 4)

   def test_filters(self):
      es, _ = store.read(["2024-01-02 tea -2.00 #food", "2024-02-02 bus -3.00 #travel"])
      self.assertEqual(len(store.between(es, "2024-01-01", "2024-01-31")), 1)
      self.assertEqual(store.with_tag(es, "TRAVEL")[0].memo, "bus")


if __name__ == "__main__":
   unittest.main()

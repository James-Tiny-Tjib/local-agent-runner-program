import unittest
from search import binary_search


class SearchTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(binary_search([], 5), -1)

    def test_single(self):
        self.assertEqual(binary_search([5], 5), 0)

    def test_last(self):
        self.assertEqual(binary_search([1, 2, 3], 3), 2)

    def test_duplicates(self):
        self.assertEqual(binary_search([1, 2, 2, 2, 3], 2), 1)

    def test_missing(self):
        self.assertEqual(binary_search([1, 2, 3], 4), -1)

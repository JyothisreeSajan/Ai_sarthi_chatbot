"""Metadata filter tests: validation of the filters the model sends to the search tool, and the
filter list returned to the frontend.

Run from the project root: python -m unittest discover -s tests -t .   (pytest also works)
"""
import unittest

from ai_search_service.api import _filters_to_list
from ai_search_service.rag.filters import clean_filters


class FiltersToListTest(unittest.TestCase):
    def test_dict_becomes_list_of_objects(self):
        self.assertEqual(_filters_to_list({"contentType": "Course"}),
                         [{"field": "contentType", "value": "Course"}])

    def test_empty(self):
        self.assertEqual(_filters_to_list({}), [])


class CleanFiltersTest(unittest.TestCase):
    def test_valid_value_is_normalised(self):
        self.assertEqual(clean_filters({"contentType": " course "}), {"contentType": "Course"})

    def test_resource_is_accepted(self):
        self.assertEqual(clean_filters({"contentType": "Resource"}), {"contentType": "Resource"})

    def test_unknown_or_empty_values_are_dropped(self):
        self.assertEqual(clean_filters({"contentType": "Video"}), {})
        self.assertEqual(clean_filters({"contentType": None}), {})
        self.assertEqual(clean_filters({"contentType": 5}), {})

    def test_language_is_not_a_filter(self):
        self.assertEqual(clean_filters({"language": "Hindi"}), {})

    def test_non_dict_is_ignored(self):
        self.assertEqual(clean_filters(None), {})
        self.assertEqual(clean_filters("Course"), {})


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""The tiered runner's selection: fail-safe and its rules must not rot."""

import unittest

import run_tiers as rt


class TestSelection(unittest.TestCase):
    def test_docs_select_only_the_invariants(self):
        self.assertEqual(
            rt.select(["docs/security.md", "README.md", "paper/prix.tex"]),
            rt.ALWAYS,
        )

    def test_unknown_path_selects_everything(self):
        for path in (
            "prix/brand_new.py",
            "pyproject.toml",
            "requirements.txt",
            "somewhere/else.txt",
        ):
            self.assertEqual(rt.select([path]), rt.all_tests(), path)

    def test_changed_test_file_selects_itself(self):
        self.assertIn("tcp", rt.select(["tests/test_tcp.py"]))

    def test_deleted_test_file_is_dropped(self):
        self.assertEqual(rt.select(["tests/test_no_longer_here.py"]), rt.ALWAYS)

    def test_rules_union(self):
        selected = rt.select(["prix/he/bfv.py", "prix/communicator/wire.py"])
        self.assertTrue({"he", "tcp"} <= selected)

    def test_dealer_package_reaches_the_dealer_tests(self):
        """A dealer method must work under record/replay and online dealer."""
        self.assertTrue(
            {"dealer", "bundles", "security"}
            <= rt.select(["prix/dealer/base.py"])
        )

    def test_bit_packing_reaches_the_fss_tests(self):
        """`prix/communicator/bits.py` backs every FSS and OneHot opening."""
        self.assertTrue(
            {"fss_opt", "spline", "grotto", "metal", "onehot", "regressions"}
            <= rt.select(["prix/communicator/bits.py"])
        )

    def test_rules_name_real_test_files(self):
        known = rt.all_tests()
        named = rt.ALWAYS | rt.CORE | rt.MODELS
        for _, tests in rt.RULES:
            named |= tests
        self.assertEqual(named - known, set())

    def test_every_test_file_is_reachable_from_some_source_rule(self):
        """A new test file needs a rule, or it only runs when edited."""
        reachable = set(rt.ALWAYS)
        for _, tests in rt.RULES:
            reachable |= tests
        self.assertEqual(rt.all_tests() - reachable, set())

    def test_undiffable_base_means_everything_changed(self):
        self.assertIsNone(
            rt.changed_files("0000000000000000000000000000000000000000")
        )


if __name__ == "__main__":
    unittest.main()

import unittest

from chain_lab.budget import merge_budget, merge_instruction


class BudgetTests(unittest.TestCase):
    def test_scarce_space_preserves_a_quarter_of_input(self):
        for available in (-500, 0, 1, 16):
            with self.subTest(available=available):
                self.assertEqual(merge_budget(1024, available), 256)
                self.assertEqual(merge_budget(2048, available), 512)

    def test_usable_space_sets_target(self):
        self.assertEqual(merge_budget(2048, 750), 750)

    def test_spare_space_still_targets_half_size(self):
        self.assertEqual(merge_budget(2048, 10000), 1024)

    def test_tiny_groups_never_request_one_token(self):
        for size in (0, 1, 4, 7):
            self.assertGreater(merge_budget(size, -1), 1)

    def test_instruction_names_target_and_priorities(self):
        text = merge_instruction(731).lower()
        for phrase in ('731 tokens', 'exact ids', 'paths', 'constraints',
                       'replacements', 'each fact once'):
            self.assertIn(phrase, text)

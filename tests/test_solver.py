import unittest

from solver2048 import solver


class SolverTests(unittest.TestCase):
    def test_merge_line_combines_each_tile_once(self):
        merged, score = solver._merge_line_left([1, 1, 1, 1])

        self.assertEqual(merged, [2, 2, 0, 0])
        self.assertEqual(score, 8)

    def test_board_round_trip(self):
        values = [
            [2, 4, 8, 16],
            [32, 64, 128, 256],
            [512, 1024, 0, 2],
            [0, 0, 4, 8],
        ]

        self.assertEqual(solver.board_to_values(solver.board_from_values(values)), values)

    def test_terminal_tile_detection(self):
        board = solver.board_from_values([[2048, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4])

        self.assertTrue(solver.contains_2048(board))


if __name__ == "__main__":
    unittest.main()

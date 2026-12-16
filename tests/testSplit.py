import unittest

OVERLAP = (725, 791, 2003)


class Split(unittest.TestCase):
    def testLegacyOverlapIsAbsentFromNewSplit(self):
        from melanoma.data import legacyOverlap, readLabels, split

        rows = readLabels()
        self.assertEqual(legacyOverlap(rows), OVERLAP)
        parts1 = split(rows)
        self.assertEqual(len(parts1), 3)
        self.assertEqual(parts1, split(rows))
        self.assertCountEqual(
            [row1 for part1 in parts1 for row1 in part1], rows
        )
        for i, part1 in enumerate(parts1):
            self.assertEqual({r.label for r in part1}, set(range(7)))
            for part2 in parts1[:i]:
                self.assertTrue(
                    {r.lesionId for r in part1}.isdisjoint(
                        r.lesionId for r in part2
                    )
                )

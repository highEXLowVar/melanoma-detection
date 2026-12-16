import unittest
from pathlib import Path

TOTAL = 10015


class Sampling(unittest.TestCase):
    def testSeededSampleMatchesTheArchivedImages(self):
        from melanoma.data import readLabels, sample

        rows = readLabels()
        selected1 = sample(rows)
        self.assertEqual(len(selected1), 28)
        self.assertEqual(
            {row1.imageId for row1 in selected1},
            {p.stem for p in Path("examples").glob("*.jpg")},
        )
        self.assertEqual(sum(row1.dx == "mel" for row1 in selected1), 8)
        self.assertEqual(len(rows), TOTAL)
        self.assertEqual(len({row1.lesionId for row1 in rows}), 7470)
        self.assertEqual(
            {row1.dx for row1 in rows if row1.positive},
            {"mel", "bcc", "akiec"},
        )
        self.assertEqual(
            {row1.label for row1 in rows if row1.dx == "akiec"}, {4}
        )

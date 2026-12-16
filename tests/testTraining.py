import tempfile
import unittest
from pathlib import Path

BATCH = 2


class Training(unittest.TestCase):
    def testTwoPhasesSaveAModelAndScoreEachTestImageOnce(self):
        from melanoma.data import ROOT, readLabels, sample
        from melanoma.train import fit

        rows = sample(readLabels())
        parts1 = (rows[2:4], rows[:2] + rows[8:10], rows[10:13])
        with tempfile.TemporaryDirectory() as temp:
            out2 = Path(temp) / "run"
            result2 = fit(
                parts1,
                ROOT / "examples",
                out2,
                epochs=1,
                fineTune=1,
                batchSize=BATCH,
            )
            self.assertEqual(result2["images"], 3)
            self.assertTrue((out2 / "best.weights.h5").is_file())
            self.assertEqual(
                len((out2 / "history.csv").read_text().splitlines()), 3
            )
            self.assertEqual(
                len((out2 / "test/predictions.csv").read_text().splitlines()),
                4,
            )
            with self.assertRaises(FileExistsError):
                fit(
                    parts1,
                    ROOT / "examples",
                    out2,
                    epochs=1,
                    fineTune=0,
                    batchSize=BATCH,
                )

import unittest
from pathlib import Path


class Replay(unittest.TestCase):
    def testPortfolioExamples(self):
        from melanoma.model import loadCheckpoint, predict

        EXPECTED = {
            "ISIC_0027102": ([0.129, 0.652, 0.190, 0.004, 0.025, 0, 0], 0.664),
            "ISIC_0026609": ([0.997, 0.002, 0.001, 0, 0, 0, 0], 0.002),
            "ISIC_0033579": (
                [0.110, 0.215, 0.054, 0.614, 0.006, 0.001, 0],
                0.808,
            ),
        }
        model = loadCheckpoint()
        paths = [Path("examples") / (name + ".jpg") for name in EXPECTED]
        lesion1, risk2 = predict(model, paths)
        for (scores, positive), actual1, binary2 in zip(
            EXPECTED.values(), lesion1, risk2, strict=True
        ):
            for want1, got2 in zip(scores, actual1, strict=True):
                self.assertAlmostEqual(want1, got2, delta=0.0006)
            self.assertAlmostEqual(positive, binary2[1], delta=0.0006)
            self.assertAlmostEqual(1 - positive, binary2[0], delta=0.0006)

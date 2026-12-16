import json
import subprocess
import sys
import unittest
from pathlib import Path


class CommandLine(unittest.TestCase):
    def testSingleImageReturnsBothScores(self):
        EXAMPLE = Path("examples/ISIC_0032425.jpg")
        result1 = subprocess.run(
            [sys.executable, "-m", "melanoma", str(EXAMPLE)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result1.returncode, 0, result1.stderr)
        scores2 = json.loads(result1.stdout)
        self.assertEqual(scores2["prediction"], "NV")
        self.assertAlmostEqual(
            scores2["lesion_type"]["NV"], 0.800944, delta=0.0001
        )
        self.assertAlmostEqual(scores2["positive"], 0.211551, delta=0.0001)
        self.assertEqual(len(scores2["lesion_type"]), 7)

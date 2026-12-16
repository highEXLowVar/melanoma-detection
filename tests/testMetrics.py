import unittest

import numpy as np

LABELS = ("mel", "mel", "bcc", "nv", "nv")


class Metrics(unittest.TestCase):
    def testDistinguishMelanomaRecallFromGroupRecall(self):
        from melanoma.data import Record
        from melanoma.evaluate import summary

        rows1 = [Record(str(i), str(i), dx) for i, dx in enumerate(LABELS)]
        scores1 = np.eye(7)[[0, 1, 3, 0, 0]]
        result2 = summary(
            rows1, scores1, np.array([0.50, 0.40, 0.80, 0.70, 0.10])
        )
        self.assertEqual(result2["melanomas"], 2)
        self.assertEqual(result2["called_mel"], 1)
        self.assertEqual(result2["mel_flagged"], 1)
        self.assertEqual(result2["missed_but_flagged"], 1)
        self.assertEqual(result2["false_positives"], 1)
        self.assertEqual(result2["group_positives"], 3)
        self.assertEqual(result2["true_positives"], 2)
        self.assertEqual(result2["correct_type"], 4)
        self.assertEqual(result2["correct_group"], 3)
        self.assertEqual(result2["confusion"][1][0], 1)

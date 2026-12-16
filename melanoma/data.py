import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CODES = ("nv", "mel", "bkl", "bcc", "akiec", "vasc", "df")
ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Record:
    imageId: str
    lesionId: str
    dx: str

    @property
    def label(self):
        return CODES.index(self.dx)

    @property
    def positive(self):
        return self.dx in {"mel", "bcc", "akiec"}


def readLabels():
    with (ROOT / "data/labels.csv").open(newline="") as source:
        return [
            Record(row["image_id"], row["lesion_id"], row["dx"])
            for row in csv.DictReader(source)
        ]


def sample(rows):
    selected2 = []
    for dx, count in [("mel", 8), ("nv", 8), ("bcc", 8), ("bkl", 4)]:
        group1 = [r for r in rows if r.dx == dx]
        indices1 = np.random.RandomState(42).choice(
            len(group1), count, replace=False
        )
        selected2.extend(group1[i] for i in indices1)
    return selected2


def legacyOverlap(rows):
    from sklearn.model_selection import train_test_split as trainTestSplit

    train1, valid2 = trainTestSplit(
        rows, test_size=0.2, random_state=42, stratify=[r.dx for r in rows]
    )
    seen1 = {r.lesionId for r in train1}
    shared2 = [r.lesionId for r in valid2 if r.lesionId in seen1]
    return len(set(shared2)), len(shared2), len(valid2)


def split(rows):
    from sklearn.model_selection import train_test_split as trainTestSplit

    labels1 = {}
    for row in rows:
        if labels1.setdefault(row.lesionId, row.dx) != row.dx:
            raise ValueError(f"Conflicting diagnoses for {row.lesionId}")

    def partition(ids1, fraction):
        return trainTestSplit(
            ids1,
            test_size=fraction,
            random_state=42,
            stratify=[labels1[i] for i in ids1],
        )

    train1, held2 = partition(sorted(labels1), 0.3)
    valid2, test2 = partition(held2, 0.5)
    groups2 = [set(ids1) for ids1 in (train1, valid2, test2)]
    return tuple(
        [r for r in rows if r.lesionId in group1] for group1 in groups2
    )

import csv
import json
from pathlib import Path

import numpy as np

from .data import ROOT, readLabels, sample
from .model import CLASSES, loadCheckpoint, predict

THRESHOLD = 0.5


def summary(rows, scores1, positive):
    truth1 = np.array([r.label for r in rows])
    group2 = np.array([r.positive for r in rows])
    mel1 = truth1 == CLASSES.index("MEL")
    predicted1 = scores1.argmax(axis=1)
    flag2 = positive >= THRESHOLD
    correct1 = truth1 == predicted1
    matrix1 = np.zeros((7, 7), dtype=int)
    np.add.at(matrix1, (truth1, predicted1), 1)
    counts2 = {
        "correct_type": correct1,
        "correct_group": group2 == flag2,
        "melanomas": mel1,
        "called_mel": mel1 & correct1,
        "mel_flagged": mel1 & flag2,
        "missed_but_flagged": mel1 & ~correct1 & flag2,
        "group_positives": group2,
        "true_positives": group2 & flag2,
        "false_positives": ~group2 & flag2,
    }
    return {
        "images": len(rows),
        **{k: int(v.sum()) for k, v in counts2.items()},
        "classes": list(CLASSES),
        "confusion": matrix1.tolist(),
    }


def scoreImages(model, rows, images, batchSize):
    paths1 = [images / f"{r.imageId}.jpg" for r in rows]
    batches2 = [
        predict(model, paths1[i : i + batchSize])
        for i in range(0, len(paths1), batchSize)
    ]
    return tuple(
        np.concatenate(parts) for parts in zip(*batches2, strict=True)
    )


def evaluate(model, rows, images, destination, batchSize=16):
    lesion1, risk2 = scoreImages(model, rows, images, batchSize)
    result2 = summary(rows, lesion1, risk2[:, 1])
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "image_id",
                "lesion_id",
                "dx",
                "prediction",
                *CLASSES,
                "negative",
                "positive",
            ]
        )
        for row, scores1, binary2 in zip(rows, lesion1, risk2, strict=True):
            writer.writerow(
                [
                    row.imageId,
                    row.lesionId,
                    row.dx,
                    CLASSES[scores1.argmax()],
                    *(f"{p:.6f}" for p in (*scores1, *binary2)),
                ]
            )
    (destination / "summary.json").write_text(
        json.dumps(result2, indent=2) + "\n"
    )
    return result2


if __name__ == "__main__":
    report2 = evaluate(
        loadCheckpoint(),
        sample(readLabels()),
        ROOT / "examples",
        Path("runs/replay"),
    )
    print("Spot check only. These images may have been used for training.")
    print(json.dumps(report2, indent=2))

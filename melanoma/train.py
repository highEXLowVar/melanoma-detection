import argparse
import csv
from pathlib import Path

import keras
import numpy as np

from .data import readLabels, split
from .evaluate import evaluate, scoreImages, summary
from .model import batch, buildModel

SEED = 42


def fit(parts, images, out, *, epochs, fineTune, batchSize):
    if epochs < 1 or fineTune < 0 or batchSize < 1:
        raise ValueError("Invalid epoch count or batch size")
    train1, valid2, test = parts
    train1 = list(train1)
    for part in parts:
        for row in part:
            path = images / f"{row.imageId}.jpg"
            if not path.is_file():
                raise FileNotFoundError(path)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "split.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["partition", "image_id", "lesion_id", "dx"])
        for name, rows in zip(
            ("train", "validation", "test"), parts, strict=True
        ):
            writer.writerows((name, r.imageId, r.lesionId, r.dx) for r in rows)

    keras.utils.set_random_seed(SEED)
    rng1 = np.random.default_rng(SEED)
    model1, base1 = buildModel()
    augment1 = keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal_and_vertical"),
            keras.layers.RandomRotation(0.5),
            keras.layers.RandomZoom(0.2),
            keras.layers.RandomBrightness(0.2, value_range=(0, 1)),
        ]
    )
    checkpoint1 = out / "best.weights.h5"
    best2 = None
    with (out / "history.csv").open("w", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(
            [
                "phase",
                "epoch",
                "melanomas",
                "called_mel",
                "false_mel",
                "false_group_flags",
            ]
        )
        for phase1, epochCount, learningRate in [
            ("heads", epochs, 1e-3),
            ("fine_tune", fineTune, 1e-5),
        ]:
            if not epochCount:
                continue
            if phase1 == "fine_tune":
                model1.load_weights(checkpoint1)
                base1.trainable = True
                for layer in base1.layers:
                    if isinstance(layer, keras.layers.BatchNormalization):
                        layer.trainable = False
            model1.compile(
                optimizer=keras.optimizers.Adam(learningRate),
                loss=["sparse_categorical_crossentropy"] * 2,
                loss_weights=[1.0, 0.5],
            )
            for epoch in range(1, epochCount + 1):
                rng1.shuffle(train1)
                for i in range(0, len(train1), batchSize):
                    rows = train1[i : i + batchSize]
                    images1 = batch(
                        [images / f"{r.imageId}.jpg" for r in rows]
                    )
                    labels1 = np.array([r.label for r in rows])
                    group2 = np.array(
                        [r.positive for r in rows], dtype=np.int32
                    )
                    model1.train_on_batch(
                        augment1(images1, training=True), [labels1, group2]
                    )
                lesion1, risk2 = scoreImages(model1, valid2, images, batchSize)
                metrics2 = summary(valid2, lesion1, risk2[:, 1])
                hits1 = metrics2["called_mel"]
                falseMel2 = (
                    sum(row[1] for row in metrics2["confusion"]) - hits1
                )
                log.writerow(
                    [
                        phase1,
                        epoch,
                        metrics2["melanomas"],
                        hits1,
                        falseMel2,
                        metrics2["false_positives"],
                    ]
                )
                stream.flush()
                rank2 = (hits1, -falseMel2, metrics2["correct_type"])
                if best2 is None or rank2 > best2:
                    best2 = rank2
                    model1.save_weights(checkpoint1)
    selected2 = buildModel(weights=None)[0]
    selected2.load_weights(checkpoint1)
    return evaluate(selected2, test, images, out / "test", batchSize)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train with separate lesions in each partition."
    )
    parser.add_argument("images", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--fine-tune", dest="fineTune", type=int, default=0)
    parser.add_argument("--batch-size", dest="batchSize", type=int, default=16)
    args = parser.parse_args()
    print(
        fit(
            split(readLabels()),
            args.images,
            args.out,
            epochs=args.epochs,
            fineTune=args.fineTune,
            batchSize=args.batchSize,
        )
    )

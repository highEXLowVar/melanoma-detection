from pathlib import Path

import keras
import numpy as np
from PIL import Image

SIZE = 299
CLASSES = ("NV", "MEL", "BKL", "BCC", "AK", "VASC", "DF")


def buildModel(weights="imagenet"):
    base = keras.applications.InceptionV3(
        include_top=False, weights=weights, input_shape=(SIZE, SIZE, 3)
    )
    base.trainable = False
    image = keras.Input((SIZE, SIZE, 3), name="image")
    features1 = base(image, training=False)
    pooled1 = keras.layers.GlobalAveragePooling2D()(features1)
    hidden2 = keras.layers.Dense(256, activation="relu", name="dense")(pooled1)
    shared2 = keras.layers.Dropout(0.3)(hidden2)
    lesion1 = keras.layers.Dense(7, activation="softmax", name="lesion_type")(
        shared2
    )
    risk2 = keras.layers.Dense(2, activation="softmax", name="cancer_risk")(
        shared2
    )
    return keras.Model(image, [lesion1, risk2]), base


def loadCheckpoint():
    model = buildModel()[0]
    with np.load(
        Path(__file__).with_name("heads.npz"), allow_pickle=False
    ) as arrays1:
        for name in ("dense", "lesion_type", "cancer_risk"):
            model.get_layer(name).set_weights(
                [arrays1[name + "_kernel"], arrays1[name + "_bias"]]
            )
    return model


def pixels(path):
    with Image.open(path) as image:
        return image.convert("RGB").resize(
            (SIZE, SIZE), Image.Resampling.BICUBIC
        )


def batch(paths1):
    return (
        np.stack([np.asarray(pixels(p), dtype=np.float32) for p in paths1])
        / 255.0
    )


def predict(model, paths1):
    lesion1, risk2 = model(batch(paths1), training=False)
    return lesion1.numpy(), risk2.numpy()

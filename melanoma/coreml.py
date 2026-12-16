from pathlib import Path

import coremltools as ct
import tensorflow as tf

from .model import SIZE, loadCheckpoint


def export(path):
    if path.exists():
        raise FileExistsError(path)
    model = loadCheckpoint()

    @tf.function(
        input_signature=[
            tf.TensorSpec([1, SIZE, SIZE, 3], tf.float32, name="image")
        ]
    )
    def forward(image):
        return tuple(model(image, training=False))

    converted1 = ct.convert(
        [forward.get_concrete_function()],
        source="tensorflow",
        convert_to="mlprogram",
        inputs=[
            ct.ImageType(
                name="image",
                shape=(1, SIZE, SIZE, 3),
                scale=1 / 255.0,
                color_layout=ct.colorlayout.RGB,
            )
        ],
        compute_precision=ct.precision.FLOAT32,
        skip_model_load=True,
    )
    spec2 = converted1.get_spec()
    OUTPUTS = {(1, 7): "lesion_type", (1, 2): "cancer_risk"}
    outputs2 = {
        tuple(output1.type.multiArrayType.shape): output1.name
        for output1 in spec2.description.output
    }
    if outputs2.keys() != OUTPUTS.keys() or len(spec2.description.output) != 2:
        raise ValueError(f"Unexpected outputs: {outputs2}")
    for shape, current1 in outputs2.items():
        ct.utils.rename_feature(spec2, current1, OUTPUTS[shape])
    spec2.description.metadata.shortDescription = (
        "HAM10000 research example. Not for diagnosis."
    )
    ct.models.MLModel(
        spec2, weights_dir=converted1.weights_dir, skip_model_load=True
    ).save(str(path))


if __name__ == "__main__":
    export(Path("Lesions.mlpackage"))

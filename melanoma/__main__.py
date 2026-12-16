import argparse
import json
import sys
from contextlib import redirect_stdout as redirectStdout
from pathlib import Path

from .model import CLASSES, loadCheckpoint, predict

NOTICE = "Research only. Not a diagnosis or a calibrated cancer probability."


def main():
    parser = argparse.ArgumentParser(
        description="Run the research checkpoint on one dermoscopic image."
    )
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"No image at {args.image}")
    with redirectStdout(sys.stderr):
        model = loadCheckpoint()
    try:
        lesion1, risk2 = predict(model, [args.image])
    except OSError as error:
        parser.error(str(error))
    output2 = {
        "use": NOTICE,
        "prediction": CLASSES[lesion1[0].argmax()],
        "lesion_type": dict(zip(CLASSES, lesion1[0].tolist(), strict=True)),
        "positive": float(risk2[0, 1]),
        "positive_labels": ["MEL", "BCC", "AK"],
    }
    print(json.dumps(output2, indent=2))


if __name__ == "__main__":
    main()

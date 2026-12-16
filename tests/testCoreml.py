import importlib.util
import tempfile
import unittest
from pathlib import Path

SIZE = 299


@unittest.skipUnless(
    importlib.util.find_spec("coremltools"), "optional Core ML tools"
)
class Export(unittest.TestCase):
    def testExportedInputAndBothScores(self):
        import coremltools as ct

        from melanoma.coreml import export

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "Lesions.mlpackage"
            export(path)
            spec1 = ct.utils.load_spec(str(path))
            (image1,) = spec1.description.input
            self.assertEqual(image1.name, "image")
            self.assertEqual(image1.type.imageType.width, SIZE)
            self.assertEqual(image1.type.imageType.height, SIZE)
            self.assertEqual(
                image1.type.imageType.colorSpace,
                ct.proto.FeatureTypes_pb2.ImageFeatureType.RGB,
            )
            outputs2 = {
                output2.name: list(output2.type.multiArrayType.shape)
                for output2 in spec1.description.output
            }
            self.assertEqual(
                outputs2, {"lesion_type": [1, 7], "cancer_risk": [1, 2]}
            )

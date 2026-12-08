"""CPU smoke/regression tests; no dataset or model training required."""
import io
import unittest

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from src.image_input import read_image, MAX_BYTES
from src.inference import InferenceEngine
from src.gradcam import create_overlay


class DemoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.engine = InferenceEngine()
        cls.image = Image.fromarray(np.random.default_rng(42).integers(0, 256, (257, 301, 3), dtype=np.uint8))

    def test_model_and_preprocessing(self):
        self.assertEqual(sum(p.numel() for p in self.engine.model.parameters()), 4204594)
        self.assertFalse(self.engine.model.training)
        expected = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([.485,.456,.406], [.229,.224,.225])])(self.image)
        torch.testing.assert_close(self.engine.preprocess(self.image), expected, rtol=0, atol=0)

    def test_prediction_and_gradcam(self):
        before = {k: v.clone() for k, v in self.engine.model.state_dict().items()}
        plain, cam = self.engine.analyze(self.image, explain=False)
        self.assertIsNone(cam)
        for target in (None, 0, 1):
            result, cam = self.engine.analyze(self.image, target_class=target)
            self.assertEqual(result['prediction'], plain['prediction'])
            self.assertAlmostEqual(result['covid_probability'], plain['covid_probability'], places=5)
            self.assertAlmostEqual(result['covid_probability'] + result['non_covid_probability'], 1, places=5)
            self.assertEqual(cam.shape, (224, 224))
            self.assertTrue(np.isfinite(cam).all())
            self.assertGreaterEqual(float(cam.min()), 0)
            self.assertLessEqual(float(cam.max()), 1)
            overlay = create_overlay(self.image, cam)
            self.assertEqual(overlay.shape, (224, 224, 3))
            self.assertTrue(np.isfinite(overlay).all())
            self.assertFalse(self.engine.model.features[-1]._forward_hooks)
        for k, v in self.engine.model.state_dict().items():
            torch.testing.assert_close(v, before[k], rtol=0, atol=0)

    def test_image_validation(self):
        for fmt in ['PNG', 'JPEG']:
            buf = io.BytesIO(); self.image.save(buf, format=fmt)
            self.assertEqual(read_image(buf.getvalue()).mode, 'RGB')
        for invalid in [b'', b'not an image', b'x' * (MAX_BYTES + 1)]:
            with self.assertRaises(ValueError): read_image(invalid)
        buf = io.BytesIO(); self.image.save(buf, format='GIF')
        with self.assertRaises(ValueError): read_image(buf.getvalue())


if __name__ == '__main__':
    unittest.main()

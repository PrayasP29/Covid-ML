"""Standalone inference CLI and thread-safe reusable inference service."""
import argparse
import json
from pathlib import Path
from threading import RLock

import numpy as np
import torch
from PIL import Image

from .gradcam import GradCAM, create_overlay, heatmap_rgb
from .image_input import read_image, build_transform
from .model_loader import load_model


class InferenceEngine:
    def __init__(self, directory=None, device='cpu'):
        if str(device) == 'cpu':
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.model, self.config = load_model(directory, device)
        self.device = device
        self.preprocess = build_transform(self.config)
        self.lock = RLock()  # A cached Streamlit model can be shared across sessions.

    def analyze(self, image, explain=True, target_class=None):
        if target_class not in (None, 0, 1):
            raise ValueError('target_class must be None, 0 or 1')
        tensor = self.preprocess(image.convert('RGB')).unsqueeze(0).to(self.device)
        with self.lock:
            if explain:
                cam, predicted, scores = GradCAM(self.model, self.model.features[-1]).generate(tensor, target_class)
            else:
                with torch.inference_mode():
                    scores = torch.softmax(self.model(tensor), dim=1)[0].cpu().numpy()
                predicted = int(scores.argmax())
                cam = None
        if not np.isfinite(scores).all() or (cam is not None and not np.isfinite(cam).all()):
            raise RuntimeError('Model produced nonfinite output.')
        mapping = self.config['class_mapping']
        result = {
            'prediction': mapping[str(predicted)], 'predicted_class': predicted,
            'model_score': float(scores[predicted]), 'covid_probability': float(scores[1]),
            'non_covid_probability': float(scores[0]),
            'gradcam_target': mapping[str(predicted if target_class is None else target_class)] if explain else None,
            'notice': 'Uncalibrated model scores. Educational research only; not a medical diagnosis.'
        }
        return result, cam


def main(argv=None):
    parser = argparse.ArgumentParser(description='Run the exported CT image classifier without training.')
    parser.add_argument('--image', required=True, type=Path)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--gradcam-dir', type=Path, help='Optional directory for heatmap and overlay PNGs')
    parser.add_argument('--target-class', choices=['predicted', '0', '1'], default='predicted')
    parser.add_argument('--opacity', type=float, default=0.4)
    args = parser.parse_args(argv)
    if not 0 <= args.opacity <= 1:
        parser.error('--opacity must be between 0 and 1')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is not available; use --device cpu')
    try:
        image = read_image(args.image)
        engine = InferenceEngine(args.model_dir, args.device)
        result, cam = engine.analyze(image, explain=args.gradcam_dir is not None,
                                     target_class=None if args.target_class == 'predicted' else int(args.target_class))
        if cam is not None:
            args.gradcam_dir.mkdir(parents=True, exist_ok=True)
            for name, pixels in [('heatmap.png', heatmap_rgb(cam)), ('overlay.png', (create_overlay(image, cam, args.opacity)*255).round().astype(np.uint8))]:
                # Avoid overwriting existing outputs or model files.
                path = args.gradcam_dir / name
                with path.open('xb') as f:
                    Image.fromarray(pixels).save(f, format='PNG')
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, RuntimeError) as e:
        parser.exit(1, f'Inference failed: {e}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

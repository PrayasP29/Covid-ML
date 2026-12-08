"""Read the existing exported weights and metadata; never train or overwrite them."""
import json
from pathlib import Path

import torch
from torch import nn
from torchvision.models import mobilenet_v3_large

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_NAME = 'mobilenetv3_covid_inference.pth'
CONFIG_NAME = 'model_config.json'


def artifact_dir(directory=None):
    candidates = [Path(directory)] if directory else [ROOT / 'models' / 'trained', ROOT / 'trained']
    for candidate in candidates:
        if all((candidate / name).is_file() for name in (WEIGHTS_NAME, CONFIG_NAME)):
            return candidate
    raise FileNotFoundError('Place both exported files in models/trained/ or trained/, or specify --model-dir.')


def load_config(directory=None):
    with (artifact_dir(directory) / CONFIG_NAME).open(encoding='utf-8') as f:
        config = json.load(f)
    if (config['architecture'] != 'mobilenet_v3_large' or config['num_classes'] != 2
            or config['class_mapping'] != {'0': 'Non-COVID-19', '1': 'COVID-19'}
            or config['input_size'] != [224, 224] or config['color_mode'] != 'RGB'
            or config['input_channels'] != 3
            or config['normalization'] != {'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]}):
        raise ValueError('Model metadata does not match the exported notebook architecture and preprocessing.')
    return config


def load_model(directory=None, device='cpu'):
    directory = artifact_dir(directory)
    config = load_config(directory)
    model = mobilenet_v3_large(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, config['num_classes'])
    model.load_state_dict(torch.load(directory / WEIGHTS_NAME, map_location='cpu', weights_only=True), strict=True)
    model.to(device).eval()
    # No parameter gradients needed for inference; Grad-CAM tracks input gradients.
    model.requires_grad_(False)
    return model, config

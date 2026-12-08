"""Input validation and deterministic preprocessing from notebook 11."""
from io import BytesIO
from pathlib import Path
import warnings

from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from torchvision.transforms import InterpolationMode

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000
FORMATS = {'PNG', 'JPEG'}


def read_image(source):
    if isinstance(source, (str, Path)):
        with open(source, 'rb') as f:
            data = f.read(MAX_BYTES + 1)
    else:
        data = source
    if not data or len(data) > MAX_BYTES:
        raise ValueError('Choose a nonempty PNG or JPEG file of at most 10 MiB.')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as img:
                if img.format not in FORMATS or getattr(img, 'n_frames', 1) != 1:
                    raise ValueError('Only single-frame PNG and JPEG images are supported (not DICOM).')
                if img.width * img.height > MAX_PIXELS:
                    raise ValueError('Image exceeds 16 megapixels.')
                # Match training: RGB conversion, no auto-rotation or windowing.
                return img.convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as e:
        raise ValueError('The file is not a readable, supported image.') from e


def build_transform(config):
    return transforms.Compose([
        transforms.Resize(tuple(config['input_size']), interpolation=InterpolationMode.BILINEAR, antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(config['normalization']['mean'], config['normalization']['std']),
    ])

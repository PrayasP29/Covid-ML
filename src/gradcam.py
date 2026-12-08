"""Grad-CAM and overlay copied from notebook 10; target model.features[-1]."""
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from matplotlib import colormaps

IMAGE_SIZE = 224

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.target_layer = target_layer
        self.activations = None

    def save_activations(
        self, module, inputs, output
    ):

        self.activations = output

    def generate(self, input_tensor, target_class=None):

        self.model.eval()

        hook = self.target_layer.register_forward_hook(
            self.save_activations
        )

        try:

            with torch.enable_grad():

                input_tensor = (
                    input_tensor.detach()
                    .requires_grad_(True)
                )

                outputs = self.model(input_tensor)

                predicted_class = outputs.argmax(
                    dim=1
                ).item()

                probabilities = torch.softmax(
                    outputs.detach(), dim=1
                )

                if target_class is None:

                    target_class = predicted_class

                # Select the target class logit
                score = outputs[0, target_class]

                # Calculate gradients
                gradients = torch.autograd.grad(
                    score,
                    self.activations
                )[0]

                # Calculate feature importance
                weights = gradients.mean(
                    dim=(2, 3),
                    keepdim=True
                )

                # Weighted combination
                cam = (
                    weights * self.activations
                ).sum(dim=1, keepdim=True)

                # Retain positive contributions
                cam = F.relu(cam)

                # Resize heatmap
                cam = F.interpolate(
                    cam,
                    size=input_tensor.shape[-2:],
                    mode="bilinear",
                    align_corners=False
                )

                cam = (
                    cam.squeeze()
                    .detach()
                    .cpu()
                    .numpy()
                )

                # Normalize between 0 and 1
                cam = cam - cam.min()

                cam = cam / (cam.max() + 1e-8)

                return (
                    cam,
                    predicted_class,
                    probabilities.cpu().numpy()[0]
                )

        finally:

            hook.remove()

            self.activations = None

def create_overlay(image, heatmap, alpha=0.4):

    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    image_array = (
        np.array(image.convert("RGB")) / 255.0
    )

    colored_heatmap = colormaps["jet"](
        heatmap
    )[:, :, :3]

    overlay = (
        (1 - alpha) * image_array
        + alpha * colored_heatmap
    )

    return np.clip(overlay, 0, 1)

def heatmap_rgb(heatmap):
    return (colormaps["jet"](heatmap)[:, :, :3] * 255).round().astype(np.uint8)

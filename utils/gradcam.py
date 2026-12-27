
import torch
import torch.nn.functional as F
import numpy as np

import matplotlib.pyplot as plt

from PIL import Image


class GradCAM:

    def __init__(self, model, target_layer, device):

        self.model = model
        self.target_layer = target_layer
        self.device = device

        self.activations = None
        self.gradients = None

    def save_activations(self, module, inputs, output):

        self.activations = output

        if output.requires_grad:
            output.register_hook(self.save_gradients)

    def save_gradients(self, gradients):

        self.gradients = gradients

    def generate(self, input_tensor, class_index):

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        self.activations = None
        self.gradients = None

        input_tensor = input_tensor.to(self.device)

        # Register temporary forward hook
        hook = self.target_layer.register_forward_hook(
            self.save_activations
        )

        try:

            with torch.enable_grad():

                output = self.model(input_tensor)

                score = output[:, class_index].sum()

                score.backward()

            if self.activations is None:
                raise RuntimeError("Activations were not captured.")

            if self.gradients is None:
                raise RuntimeError("Gradients were not captured.")

            activations = self.activations.detach()
            gradients = self.gradients.detach()

            weights = torch.mean(
                gradients,
                dim=(2, 3),
                keepdim=True
            )

            cam = torch.sum(
                weights * activations,
                dim=1,
                keepdim=True
            )

            cam = F.relu(cam)

            cam = cam - cam.min()

            cam = cam / (cam.max() + 1e-8)

            cam = F.interpolate(
                cam,
                size=(224, 224),
                mode="bilinear",
                align_corners=False
            )

            return cam.squeeze().cpu().numpy()

        finally:

            hook.remove()

            self.model.zero_grad(set_to_none=True)


def generate_gradcam(
    image,
    model,
    test_transform,
    class_names,
    device,
    target_class=None
):

    image = image.convert("RGB")

    input_tensor = test_transform(image).unsqueeze(0)

    # MobileNetV2 final convolutional feature block
    target_layer = model.features[-1]

    model.eval()

    with torch.no_grad():

        output = model(input_tensor.to(device))

        predicted_index = output.argmax(dim=1).item()

    if target_class is None:
        target_class = predicted_index

    gradcam = GradCAM(
        model,
        target_layer,
        device
    )

    cam = gradcam.generate(
        input_tensor,
        target_class
    )

    heatmap = plt.get_cmap("jet")(cam)[:, :, :3]

    heatmap = (heatmap * 255).astype(np.uint8)

    heatmap_image = Image.fromarray(heatmap)

    original_image = image.resize((224, 224))

    overlay = Image.blend(
        original_image,
        heatmap_image,
        alpha=0.4
    )

    return {
        "original": original_image,
        "heatmap": heatmap_image,
        "overlay": overlay,
        "predicted_class": class_names[predicted_index],
        "target_class": class_names[target_class],
        "cam_array": cam
    }

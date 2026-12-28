
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image


# -------------------------------------------------
# Automatically select target layer for each model
# -------------------------------------------------

def get_target_layer(model, model_name):

    model_name = model_name.lower()

    if model_name == "custom_cnn":

        return model.features[-2]

    elif model_name in ["mobilenetv2", "mobilenet_v2"]:

        return model.features[-1]

    elif model_name == "resnet50":

        return model.layer4[-1]

    elif model_name == "efficientnet_b0":

        return model.features[-1]

    else:
        raise ValueError(
            f"Grad-CAM not supported for model: {model_name}"
        )


# -------------------------------------------------
# Grad-CAM Class
# -------------------------------------------------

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

        hook = self.target_layer.register_forward_hook(
            self.save_activations
        )

        try:

            with torch.enable_grad():

                output = self.model(input_tensor)

                if class_index < 0 or class_index >= output.shape[1]:
                    raise ValueError(
                        f"Invalid class index: {class_index}"
                    )

                score = output[:, class_index].sum()

                score.backward()

            if self.activations is None:
                raise RuntimeError(
                    "Grad-CAM activations were not captured."
                )

            if self.gradients is None:
                raise RuntimeError(
                    "Grad-CAM gradients were not captured."
                )

            activations = self.activations.detach()
            gradients = self.gradients.detach()

            # Calculate channel importance weights
            weights = torch.mean(
                gradients,
                dim=(2, 3),
                keepdim=True
            )

            # Weighted combination of feature maps
            cam = torch.sum(
                weights * activations,
                dim=1,
                keepdim=True
            )

            # Apply ReLU
            cam = F.relu(cam)

            # Normalize CAM
            cam = cam - cam.amin(
                dim=(2, 3),
                keepdim=True
            )

            cam = cam / (
                cam.amax(dim=(2, 3), keepdim=True) + 1e-8
            )

            # Resize to original input dimensions
            cam = F.interpolate(
                cam,
                size=input_tensor.shape[-2:],
                mode="bilinear",
                align_corners=False
            )

            return cam.squeeze(0).squeeze(0).cpu().numpy()

        finally:

            hook.remove()

            self.model.zero_grad(set_to_none=True)


# -------------------------------------------------
# Generate Grad-CAM Visualization
# -------------------------------------------------

def generate_gradcam(
    image,
    model,
    test_transform,
    class_names,
    device,
    model_name,
    target_class=None
):

    image = image.convert("RGB")

    # Transform image
    input_tensor = test_transform(image).unsqueeze(0)

    # Automatically select target layer
    target_layer = get_target_layer(
        model,
        model_name
    )

    model.eval()

    # Get predicted class
    with torch.no_grad():

        output = model(input_tensor.to(device))

        predicted_index = output.argmax(dim=1).item()

    # Use predicted class if target class is not provided
    if target_class is None:
        target_class = predicted_index

    if not 0 <= target_class < len(class_names):
        raise ValueError("Invalid target class index.")

    # Generate Grad-CAM
    gradcam = GradCAM(
        model=model,
        target_layer=target_layer,
        device=device
    )

    cam = gradcam.generate(
        input_tensor=input_tensor,
        class_index=target_class
    )

    # Convert CAM to heatmap
    heatmap = plt.get_cmap("jet")(cam)[:, :, :3]

    heatmap = (heatmap * 255).astype(np.uint8)

    heatmap_image = Image.fromarray(heatmap)

    # Resize original image to CAM dimensions
    original_image = image.resize(
        (cam.shape[1], cam.shape[0])
    )

    # Overlay heatmap on original image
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

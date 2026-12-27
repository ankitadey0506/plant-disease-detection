
import torch
import torch.nn as nn
from torchvision import models


import torch.nn as nn
from torchvision import models


def get_model(model_name, num_classes, pretrained=True):

    model_name = model_name.lower()

    # ---------------------------
    # Custom CNN
    # ---------------------------
    if model_name == "custom_cnn":

        class CustomCNN(nn.Module):

            def __init__(self, num_classes):
                super().__init__()

                self.features = nn.Sequential(
                    nn.Conv2d(3, 32, 3, padding=1),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),

                    nn.Conv2d(32, 64, 3, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),

                    nn.Conv2d(64, 128, 3, padding=1),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),

                    nn.Conv2d(128, 256, 3, padding=1),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True),
                    nn.AdaptiveAvgPool2d((1, 1))
                )

                self.classifier = nn.Sequential(
                    nn.Flatten(),
                    nn.Dropout(0.4),
                    nn.Linear(256, num_classes)
                )

            def forward(self, x):
                x = self.features(x)
                x = self.classifier(x)
                return x

        model = CustomCNN(num_classes)

    # ---------------------------
    # MobileNetV2
    # ---------------------------
    elif model_name in ["mobilenetv2", "mobilenet_v2"]:

        weights = (
            models.MobileNet_V2_Weights.DEFAULT
            if pretrained else None
        )

        model = models.mobilenet_v2(weights=weights)

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            num_classes
        )

    # ---------------------------
    # ResNet50
    # ---------------------------
    elif model_name == "resnet50":

        weights = (
            models.ResNet50_Weights.DEFAULT
            if pretrained else None
        )

        model = models.resnet50(weights=weights)

        model.fc = nn.Linear(
            model.fc.in_features,
            num_classes
        )

    # ---------------------------
    # EfficientNetB0
    # ---------------------------
    elif model_name == "efficientnet_b0":

        weights = (
            models.EfficientNet_B0_Weights.DEFAULT
            if pretrained else None
        )

        model = models.efficientnet_b0(weights=weights)

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            num_classes
        )

    else:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    return model


def load_model(checkpoint_path):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model_name = checkpoint["architecture"]
    class_names = checkpoint["class_names"]
    num_classes = checkpoint["num_classes"]
    image_size = checkpoint["image_size"]

    model = get_model(
        model_name=model_name,
        num_classes=num_classes
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(device)
    model.eval()

    return {
        "model": model,
        "device": device,
        "class_names": class_names,
        "model_name": model_name,
        "image_size": image_size,
        "test_accuracy": checkpoint.get("test_accuracy")
    }

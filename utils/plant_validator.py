
import torch
from transformers import CLIPProcessor, CLIPModel


class PlantLeafValidator:

    def __init__(self, threshold=0.05):

        self.device = (
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        self.threshold = threshold

        self.model_name = "openai/clip-vit-base-patch32"

        self.model = CLIPModel.from_pretrained(
            self.model_name,
            token=False
        ).to(self.device)

        self.processor = CLIPProcessor.from_pretrained(
            self.model_name,
            token=False
        )

        self.model.eval()

        self.leaf_labels = [
            "a close-up photograph of a healthy plant leaf",
            "a close-up photograph of a diseased plant leaf",
            "a photograph of multiple plant leaves",
            "a photograph of a plant leaf with spots",
        ]

        self.non_leaf_labels = [
            "a photograph of a dog or cat",
            "a photograph of a human",
            "a photograph of a car",
            "a photograph of a building",
            "a photograph of flowers",
            "a photograph of fruits",
            "a photograph of furniture",
            "a photograph of an everyday object",
            "a photograph of a landscape",
            "a photograph of soil or gardening equipment",
        ]

        self.labels = (
            self.leaf_labels + self.non_leaf_labels
        )

    @torch.inference_mode()
    def validate(self, image):

        inputs = self.processor(
            text=self.labels,
            images=image.convert("RGB"),
            return_tensors="pt",
            padding=True
        ).to(self.device)

        outputs = self.model(**inputs)

        scores = outputs.logits_per_image.softmax(
            dim=1
        )[0]

        scores = scores.cpu().numpy()

        leaf_score = max(
            scores[i]
            for i, label in enumerate(self.labels)
            if label in self.leaf_labels
        )

        non_leaf_score = max(
            scores[i]
            for i, label in enumerate(self.labels)
            if label in self.non_leaf_labels
        )

        margin = float(leaf_score - non_leaf_score)

        return {
            "valid": margin > self.threshold,
            "leaf_score": float(leaf_score),
            "non_leaf_score": float(non_leaf_score),
            "margin": margin
        }

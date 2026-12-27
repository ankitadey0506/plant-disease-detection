
import torch
from PIL import Image


def predict_disease(
    image,
    model,
    device,
    class_names,
    transform,
    top_k=3
):

    # Ensure RGB image
    image = image.convert("RGB")

    # Preprocessing
    image_tensor = transform(image)
    image_tensor = image_tensor.unsqueeze(0).to(device)

    # Prediction
    with torch.inference_mode():

        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        top_probabilities, top_indices = torch.topk(
            probabilities,
            k=min(top_k, len(class_names)),
            dim=1
        )

    predicted_index = top_indices[0][0].item()

    predicted_name = class_names[predicted_index]

    confidence = top_probabilities[0][0].item() * 100

    # Top-k results
    top_predictions = []

    for probability, index in zip(
        top_probabilities[0],
        top_indices[0]
    ):

        top_predictions.append({
            "disease": class_names[index.item()],
            "confidence": probability.item() * 100
        })

    return {
        "predicted_class": predicted_name,
        "confidence": confidence,
        "top_predictions": top_predictions
    }

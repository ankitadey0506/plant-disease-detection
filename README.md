# Plant Disease Detection

A deep learning-based Plant Disease Detection System that identifies potential plant diseases from leaf images using PyTorch and Streamlit.

## Features
- **Leaf Validation**: Checks whether the uploaded image is a plant leaf.
- **Disease Classification**: Predicts plant diseases using trained deep learning models.
- **Top-3 Predictions**: Displays the three most likely disease classes with confidence scores.
- **Disease Information**: Provides symptoms, prevention, and management recommendations.
- **Grad-CAM Visualization**: Highlights image regions that influenced the model's prediction.
- **Limited Class Coverage:** Supports classification across 38 plant disease and healthy leaf categories included in the PlantVillage dataset. Diseases outside these classes may not be identified correctly.

## Dataset

This project uses the PlantVillage Dataset (Color) from Kaggle.

- Dataset: PlantVillage Dataset (Color)
- Source: [Kaggle – PlantVillage Dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
- Number of Classes: 38
- Purpose: Plant disease classification and detection using deep learning.

## Model Architectures

The project supports multiple architectures:

- Custom CNN
- MobileNetV2
- ResNet50
- EfficientNetB0

The selected trained model is configured through an environment variable.

## Tech Stack

- Python
- PyTorch
- Torchvision
- Streamlit


## Project Structure

```
├── model/                  # Trained model checkpoints
├── utils/
│   ├── disease_info.py
│   ├── gradcam.py
│   ├── model_loader.py
│   ├── plant_validator.py
│   ├── prediction.py
│   └── preprocessing.py
├── app.py
├── requirements.txt
└── .gitignore
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/ankitadey0506/plant-disease-detection.git
cd plant-disease-detection
```

2. Create and activate a virtual environment:

```bash
python -m venv venv
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Create a .env file in the project root:

```env
MODEL_NAME=your_model_name.pth
```

5. Place the trained model checkpoint inside the `model/` directory.

## Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to access the application.

## Note

- The system supports only the 38 classes available in the PlantVillage dataset. It is not designed to identify diseases outside these categories.
- The trained model checkpoint is not included in the repository. A compatible checkpoint must be placed in the `model/` directory before running the application.
- Disease predictions are intended for informational purposes and should not be considered a definitive agricultural diagnosis.

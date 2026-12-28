
import streamlit as st

from pathlib import Path
from PIL import Image
import os
from dotenv import load_dotenv

from utils.model_loader import load_model
from utils.preprocessing import get_test_transform
from utils.prediction import predict_disease
from utils.disease_info import get_disease_info
from utils.gradcam import generate_gradcam
from utils.plant_validator import PlantLeafValidator


load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

MODEL_NAME = os.getenv("MODEL_NAME")

if not MODEL_NAME:
    raise ValueError(
        "MODEL_NAME is not configured in .env"
    )

MODEL_PATH = BASE_DIR / "model" / MODEL_NAME

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def get_loaded_model():

    return load_model(MODEL_PATH)


try:
    model_data = get_loaded_model()

    model = model_data["model"]
    device = model_data["device"]
    class_names = model_data["class_names"]
    model_name = model_data["model_name"]
    image_size = model_data["image_size"]

    transform = get_test_transform(image_size)

except Exception as e:

    st.error(f"Could not load the model: {e}")
    st.stop()

# --------------------------------------------------
# PLANT LEAF VALIDATOR
# --------------------------------------------------

@st.cache_resource
def get_leaf_validator():

    return PlantLeafValidator(threshold=0.05)

try:

    leaf_validator = get_leaf_validator()

except Exception as e:

    st.error(f"Could not load leaf validator: {e}")
    st.stop()


# --------------------------------------------------
# CUSTOM HEADER
# --------------------------------------------------

st.markdown("""
<style>
.main {
    background-color: #F8FAF8;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(120deg, #14532D, #15803D);
    padding: 35px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
}

.hero p {
    color: #E5F5E8;
    font-size: 17px;
}

.result-card {
    background-color: #EAF7ED;
    padding: 20px;
    border-radius: 12px;
    border-left: 5px solid #15803D;
}

.section-heading {
    color: #166534;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🌿 Plant Disease Detection</h1>
    <p>
        Intelligent Plant Disease Detection System
    </p>
    <p>
        Identify potential plant diseases using
        deep learning and image analysis.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model Architecture", "MobileNetV2")

with col2:
    st.metric("Dataset", "PlantVillage")

with col3:
    st.metric("Disease Classes", len(class_names))


st.divider()


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.markdown(
    '<h3 class="section-heading">🔍 Disease Detection</h3>',
    unsafe_allow_html=True
)

st.write(
    "Upload a clear image of a plant leaf to analyze its health."
)

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"],
    key="leaf_upload"
)


if uploaded_file is not None:

    if st.session_state.get("last_uploaded_file") != uploaded_file.file_id:

        st.session_state.pop("results", None)
        st.session_state.pop("analyzed_image", None)
        st.session_state.pop("gradcam_result", None)

        st.session_state["last_uploaded_file"] = uploaded_file.file_id

else:

    st.session_state.pop("results", None)
    st.session_state.pop("analyzed_image", None)
    st.session_state.pop("gradcam_result", None)
    st.session_state.pop("last_uploaded_file", None)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 1])

    with col1:

        st.markdown("#### Uploaded Image")

        st.image(
            image,
            use_container_width=True
        )

    with col2:

        st.markdown("#### Image Analysis")

        st.write(
            "Your image is ready for disease classification."
        )

        if st.button(
            "🔍 Analyze Leaf Image",
            type="primary",
            use_container_width=True
        ):
            st.session_state.pop("results", None)
            st.session_state.pop("analyzed_image", None)
            st.session_state.pop("gradcam_result", None)

            # STAGE 1: LEAF IMAGE VALIDATION
            with st.spinner("Checking whether this is a leaf image..."):

                validation = leaf_validator.validate(image)

            if not validation["valid"]:
                st.error(
                    "❌ Invalid image! "
                    "Please upload a clear plant leaf photograph."
                )

                st.session_state.pop("results", None)
                st.session_state.pop("analyzed_image", None)

            else:
                st.success("✅ Leaf image accepted!")

                # STAGE 2: DISEASE CLASSIFICATION
                with st.spinner("Analyzing image..."):

                    results = predict_disease(
                        image=image,
                        model=model,
                        device=device,
                        class_names=class_names,
                        transform=transform,
                        top_k=3
                    )

                    st.session_state["results"] = results
                    st.session_state["analyzed_image"] = image

    # ----------------------------------------------
    # RESULTS
    # ----------------------------------------------

    if "results" in st.session_state:

        results = st.session_state["results"]

        st.divider()

        st.markdown("## 🌱 Detection Results")

        col1, col2 = st.columns([2, 1])

        with col1:

            st.success(
                f"Prediction: {results['predicted_class']}"
            )

        with col2:

            st.metric(
                "Confidence",
                f"{results['confidence']:.2f}%"
            )

        # Top predictions
        st.markdown("### Top 3 Predictions")

        for item in results["top_predictions"]:

            st.write(
                f"**{item['disease']}**"
            )

            st.progress(
                min(item["confidence"] / 100, 1.0)
            )

            st.caption(
                f"{item['confidence']:.2f}%"
            )

        # ------------------------------------------
        # DISEASE INFORMATION
        # ------------------------------------------

        st.divider()

        st.markdown("### 🌿 Plant Health Information")

        info = get_disease_info(
            results["predicted_class"]
        )

        st.markdown(f"**Plant:** {info['plant']}")
        st.markdown(f"**Condition:** {info['disease']}")

        # Create two columns
        col1, col2 = st.columns(2)

        # Symptoms - Left Column
        with col1:
            st.markdown("#### Symptoms")

            for symptom in info["symptoms"]:
                st.markdown(f"- {symptom}")

        # Prevention and Care - Right Column
        with col2:
            st.markdown("#### Prevention and Care")

            for advice in info["management"]:
                st.markdown(f"- {advice}")

        
        # ==========================================
        # GRAD-CAM VISUALIZATION
        # ==========================================

        st.divider()

        st.markdown("### 🔍 Grad-CAM Visualization")

        st.write(
            "Visualize the image regions that influenced "
            "the model's prediction."
        )

        if st.button(
            "Generate Grad-CAM",
            use_container_width=True
        ):

            with st.spinner("Generating Grad-CAM..."):

                try:

                    gradcam_result = generate_gradcam(
                        image=st.session_state["analyzed_image"],
                        model=model,
                        test_transform=transform,
                        class_names=class_names,
                        device=device,
                        model_name=model_name
                    )

                    st.success(
                        "Grad-CAM generated successfully!"
                    )

                    st.write(
                        "**Explained prediction:**",
                        gradcam_result["predicted_class"].replace(
                            "___", " - "
                        ).replace("_", " ")
                    )

                    col1, col2, col3 = st.columns(3)

                    with col1:

                        st.image(
                            gradcam_result["original"],
                            caption="Original Image",
                            use_container_width=True
                        )

                    with col2:

                        st.image(
                            gradcam_result["heatmap"],
                            caption="Grad-CAM Heatmap",
                            use_container_width=True
                        )

                    with col3:

                        st.image(
                            gradcam_result["overlay"],
                            caption="Heatmap Overlay",
                            use_container_width=True
                        )

                    st.caption(
                        "Red and yellow regions indicate stronger "
                        "activation for the selected class. "
                        "Blue regions indicate weaker activation. "
                        "This visualization explains model behavior "
                        "and is not a definitive disease diagnosis."
                    )

                except Exception as e:

                    st.error(
                        f"Grad-CAM generation failed: {e}"
                    )


else:

    st.info(
        "Upload a plant leaf image to get started."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Plant Disease Detection | Developed using PyTorch and Streamlit"
)

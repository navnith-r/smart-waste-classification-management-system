import streamlit as st
import numpy as np
from PIL import Image
from pathlib import Path

st.set_page_config(page_title="Smart Waste Classifier", page_icon="♻️")
st.title("♻️ Smart Waste Classification & Management System")
st.write("Upload a waste image to classify it as recyclable, organic, or non-recyclable.")
MODEL_PATH = Path("models/waste_classifier.keras")
CLASSES = ["Organic", "Recyclable", "Non-Recyclable"]

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    import tensorflow as tf
    return tf.keras.models.load_model(MODEL_PATH)

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
model = load_model()
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded waste image", use_container_width=True)
    if model is None:
        st.warning("A trained model is not included because it must be trained on a labelled waste-image dataset. Follow README.md to train and create models/waste_classifier.keras.")
    else:
        import tensorflow as tf
        resized = image.resize((224, 224))
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        prediction = model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
        index = int(np.argmax(prediction))
        st.subheader(f"Prediction: {CLASSES[index]}")
        st.metric("Model confidence", f"{float(prediction[index]) * 100:.1f}%")
        st.progress(float(prediction[index]))
        if CLASSES[index] == "Organic":
            st.info("Suggested action: place in the organic / compost bin.")
        elif CLASSES[index] == "Recyclable":
            st.info("Suggested action: clean if needed and place in the recycling bin.")
        else:
            st.info("Suggested action: place in the designated general-waste stream.")
else:
    st.info("For best results, upload a clear image with one waste item visible.")

st.divider()
st.caption("Educational prototype. Verify local waste-management rules; model predictions can be wrong.")

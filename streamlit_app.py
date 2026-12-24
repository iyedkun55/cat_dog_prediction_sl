
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.title("Image Classification App")
st.write("Upload an image to get a prediction.")

# Load the trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model.h5")

model = load_model()

# Replace with your actual classes
class_names = ["Cat", "Dog"]

# Upload an image
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Display the image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", width=300)

    # Preprocess the image
    img = image.resize((32, 32))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    # Prediction
    prediction = model.predict(img)[0]

    # Handle binary classification
    if len(prediction) == 1:
        prediction = np.array([
            1 - prediction[0],
            prediction[0]
        ])

    predicted_class = np.argmax(prediction)
    confidence = prediction[predicted_class] * 100

    # Display results
    st.success(f"Prediction: {class_names[predicted_class]}")
    st.write(f"Confidence: {confidence:.2f}%")

    st.bar_chart(dict(zip(class_names, prediction)))

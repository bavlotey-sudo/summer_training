import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("CNN1.keras")
# OR
# model = tf.keras.models.load_model("CNN1.h5")

class_names = ["Naruto", "Sakura", "Sasuke"]

st.title("Naruto Character Classifier")

uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    img = Image.open(uploaded_file).convert("RGB")

    st.image(
        img,
        caption="Uploaded Image",
        use_container_width=True
    )

    # Same size used during training
    img = img.resize((500, 500))

    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    predicted_index = np.argmax(prediction)

    st.success(
        f"Predicted Character: {class_names[predicted_index]}"
    )

    st.write("Prediction Probabilities:")
    st.write(
        {
            class_names[i]: float(prediction[0][i])
            for i in range(len(class_names))
        }
    )
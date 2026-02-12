import streamlit as st
from PIL import Image
from image_captioning import image_captioning
from text_classifier import preprocess_function


st.title("Image Captioning Demo")

st.title("Toxic Content Detection App")
st.write("App loaded successfully")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    caption = image_captioning(image)

    st.write("Image Caption:")
    st.write(caption)

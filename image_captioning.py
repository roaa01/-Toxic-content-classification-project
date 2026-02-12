import streamlit as st
from transformers import pipeline


@st.cache_resource
def load_model():
    return pipeline(
        task="image-text-to-text",  # <-- updated task name
        model="Salesforce/blip-image-captioning-base",
        device=-1
    )


caption_pipeline = load_model()

def image_captioning(image):
    return caption_pipeline({"images": [image], "text": ""})[0]["generated_text"]




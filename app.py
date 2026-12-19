
import streamlit as st
from transformers import pipeline
from PIL import Image

st.set_page_config(
    page_title="Image Recognition",
    page_icon="🖼️"
)

st.title("🖼️ Image Recognition System")
st.write("Upload an image to recognize objects using AI.")

@st.cache_resource
def load_model():
    return pipeline(
        "image-classification",
        model="google/vit-base-patch16-224"
    )

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button("Recognize Image"):

        with st.spinner("AI is recognizing your image..."):

            classifier = load_model()
            results = classifier(image)

        st.subheader("Recognition Results")

        for result in results:
            st.write(
                f"**{result['label']}**"
            )
            st.progress(float(result["score"]))
            st.write(
                f"Confidence: {result['score']*100:.2f}%"
            )

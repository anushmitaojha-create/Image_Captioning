import json
import pickle
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf

from PIL import Image, UnidentifiedImageError
from huggingface_hub import hf_hub_download

from tensorflow.keras.applications.inception_v3 import (
    InceptionV3,
    preprocess_input
)
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.preprocessing.sequence import pad_sequences


# Hugging Face model details
HF_REPO_ID = "anushmita/image-caption-generator"
MODEL_FILENAME = "image_caption_model.keras"

# Files stored in the GitHub repository
TOKENIZER_PATH = Path("tokenizer.pkl")
CONFIG_PATH = Path("caption_config.json")


# Streamlit page settings
st.set_page_config(
    page_title="Image Caption Generator",
    page_icon="",
    layout="centered"
)

st.title("Image Caption Generator")

st.write(
    "Upload an image and generate a natural-language caption "
    "using an InceptionV3 image encoder and an LSTM decoder."
)


@st.cache_resource(show_spinner="Loading the captioning model...")
def load_components():

    """Load the trained model, tokenizer and image encoder."""

    # Download trained model from Hugging Face
    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=MODEL_FILENAME,
        repo_type="model"
    )

    # Check whether tokenizer and configuration exist
    missing_files = [
        str(path)
        for path in (TOKENIZER_PATH, CONFIG_PATH)
        if not path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Required files are missing: "
            + ", ".join(missing_files)
            + ". Upload these files to GitHub."
        )

    # Load trained LSTM model
    model = tf.keras.models.load_model(model_path)

    # Load tokenizer
    with TOKENIZER_PATH.open("rb") as file:
        tokenizer = pickle.load(file)

    # Load configuration
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)

    # Load InceptionV3 for image feature extraction
    image_encoder = InceptionV3(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(299, 299, 3)
    )

    # Create reverse word dictionary
    index_to_word = {
        index: word
        for word, index in tokenizer.word_index.items()
    }

    return (
        model,
        tokenizer,
        config,
        image_encoder,
        index_to_word
    )


def extract_image_features(image, image_encoder):

    """Extract image features using InceptionV3."""

    image = image.convert("RGB").resize((299, 299))

    image_array = img_to_array(image)

    image_array = np.expand_dims(image_array, axis=0)

    image_array = preprocess_input(image_array)

    features = image_encoder.predict(
        image_array,
        verbose=0
    )

    return features.astype("float32")


def generate_caption(
    image,
    model,
    tokenizer,
    config,
    image_encoder,
    index_to_word
):

    """Generate a caption one word at a time."""

    max_length = int(config["max_length"])

    start_token = config.get("start_token", "startseq")
    end_token = config.get("end_token", "endseq")

    if start_token not in tokenizer.word_index:
        raise ValueError(
            "Start token is missing from the tokenizer."
        )

    # Extract image features
    image_features = extract_image_features(
        image,
        image_encoder
    )

    # Start caption sequence
    generated_ids = [
        tokenizer.word_index[start_token]
    ]

    # Predict words one by one
    for _ in range(max_length - 1):

        padded_sequence = pad_sequences(
            [generated_ids],
            maxlen=max_length,
            padding="post"
        )

        probabilities = model.predict(
            {
                "image_input": image_features,
                "text_input": padded_sequence
            },
            verbose=0
        )[0]

        next_id = int(np.argmax(probabilities))

        next_word = index_to_word.get(next_id, "")

        if not next_word or next_word == end_token:
            break

        if next_word == start_token:
            break

        generated_ids.append(next_id)

    # Convert predicted word IDs into text
    words = [
        index_to_word.get(token_id, "")
        for token_id in generated_ids[1:]
    ]

    caption = " ".join(
        word for word in words if word
    ).strip()

    if not caption:
        return "The model could not generate a caption for this image."

    return caption[0].upper() + caption[1:]


# Image upload section
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
    help="Upload a JPG or PNG image."
)


if uploaded_file is not None:

    try:

        uploaded_image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.image(
            uploaded_image,
            caption="Uploaded image",
            use_container_width=True
        )

        if st.button(
            "Generate caption",
            type="primary"
        ):

            try:

                model, tokenizer, config, image_encoder, index_to_word = (
                    load_components()
                )

                with st.spinner(
                    "Analyzing the image and generating a caption..."
                ):

                    caption = generate_caption(
                        uploaded_image,
                        model,
                        tokenizer,
                        config,
                        image_encoder,
                        index_to_word
                    )

                st.subheader("Generated caption")

                st.success(caption)

            except FileNotFoundError as error:

                st.error(str(error))

            except Exception as error:

                st.error(
                    f"Could not generate a caption: {error}"
                )

    except (UnidentifiedImageError, OSError):

        st.error(
            "The uploaded file could not be read as an image."
        )

else:

    st.info("Upload an image to get started.")

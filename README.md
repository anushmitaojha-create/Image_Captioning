# Image Caption Generator Using Deep Learning

A Deep Learning project that aims to automatically generate meaningful natural-language descriptions of images using a **CNN-LSTM Encoder-Decoder architecture**.

The project uses **InceptionV3** for image feature extraction and **LSTM (Long Short-Term Memory)** for generating captions word by word.

## Project Objective

The objective is to develop an image captioning system that can understand the visual contents of an image and automatically generate a descriptive sentence.

**Example:**
- Input: An image of a dog running through a grassy field.
- Output: "A dog is running through a grassy field."

## Model Architecture

The project uses two major components:

### 1. CNN – InceptionV3
- Extracts important visual features from images.
- Uses pretrained ImageNet weights.
- Converts images into feature representations.

### 2. LSTM – Long Short-Term Memory
- Processes caption sequences.
- Learns relationships between words.
- Predicts the next word based on image features and previously generated words.

### Workflow

```text
       Input Image
            |
            v
    Image Preprocessing
            |
            v
     InceptionV3 (CNN)
            |
            v
    Feature Extraction
            |
            v
      Image Features
            |
            +------------------+
                               |
     Flickr8k Captions         |
            |                  |
            v                  |
   Caption Preprocessing       |
            |                  |
            v                  |
       Tokenization            |
            |                  |
            v                  |
    Numerical Sequences        |
            |                  |
            +------------------+
                     |
                     v
               LSTM Decoder
                     |
                     v
            Next Word Prediction
                     |
                     v
             Generated Caption
```

## Dataset

This project uses the **Flickr8k Dataset**, which contains images paired with multiple human-written captions.

Dataset components:
- `Images/` – Contains image files.
- `captions.txt` – Contains image filenames and their corresponding captions.

The dataset is downloaded using KaggleHub.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow / Keras | Deep Learning |
| InceptionV3 | Image feature extraction |
| LSTM | Caption generation |
| NumPy | Numerical operations |
| Pandas | Dataset handling |
| Matplotlib | Image visualization |
| PIL | Image processing |
| NLTK | Natural Language Processing |
| KaggleHub | Dataset downloading |

## Repository Structure

```text
Image-Caption-Generator/
│
├── Image_Caption_Generator.ipynb
├── README.md
├── ALGORITHM.md
│
├── models/
├── outputs/
└── requirements.txt
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd Image-Caption-Generator
```

### 2. Install Dependencies

```bash
pip install tensorflow numpy pandas matplotlib pillow nltk kagglehub
```

### 3. Download the Dataset

The Flickr8k dataset is downloaded through KaggleHub in the notebook.

```python
import kagglehub

path = kagglehub.dataset_download("adityajn105/flickr8k")

print("Dataset downloaded to:", path)
```

### 4. Run the Notebook

Open `Image_Caption_Generator.ipynb` using Jupyter Notebook, JupyterLab, or Google Colab.

Run the cells sequentially.

## Implementation Steps

- [x] Import required libraries.
- [x] Download Flickr8k dataset.
- [x] Load and explore image files.
- [x] Load and inspect caption annotations.
- [ ] Caption preprocessing and cleaning.
- [ ] Tokenization and sequence padding.
- [ ] Image preprocessing.
- [ ] InceptionV3 feature extraction.
- [ ] LSTM model development.
- [ ] Model training and validation.
- [ ] Caption generation for new images.

*Note: The checked items represent the current notebook's initial implementation. The remaining items are planned development stages.*

## Future Improvements

- Implement attention mechanisms.
- Experiment with beam search for better caption generation.
- Evaluate performance using BLEU scores.
- Develop a user-friendly web interface.
- Improve caption accuracy and contextual understanding.

## Documentation

For a detailed explanation of the project algorithm, refer to:

[ALGORITHM.md](ALGORITHM.md)



If you find this project interesting, consider giving the repository a star.

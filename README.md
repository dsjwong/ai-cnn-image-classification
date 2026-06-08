# CNN Image Classification

A convolutional neural network (CNN) built with Keras/TensorFlow for multi-class image classification. Includes a trained model saved in `.keras` format for inference without retraining.

## Overview

Implements a CNN pipeline — from raw image loading and augmentation through to model training, evaluation, and serialisation. The saved model allows direct inference on new images.

## Tech Stack

- **Language:** Python 3
- **Libraries:** TensorFlow/Keras, NumPy, matplotlib
- **Model format:** `.keras`
- **Environment:** Jupyter Notebook

## Key Concepts

- Convolutional and pooling layers
- Data augmentation for regularisation
- Categorical cross-entropy loss and softmax output
- Model checkpointing and serialisation

## Project Structure

```
ai-cnn-image-classification/
├── cnn_image_classification.ipynb      # Training, evaluation and inference notebook
└── cnn_model.keras     # Saved trained model
```

## How to Run

```bash
pip install tensorflow numpy matplotlib jupyter
jupyter notebook cnn_image_classification.ipynb
```

To load the saved model directly:

```python
from tensorflow import keras
model = keras.models.load_model("cnn_model.keras")
predictions = model.predict(your_image_array)
```

## Environment

Developed and tested with:

- Python 3.9+
- Jupyter Notebook / JupyterLab

Install dependencies:

```bash
pip install -r requirements.txt      # if provided
# or manually: pip install numpy pandas matplotlib scikit-learn torch torchvision
```

Open notebooks in order — each notebook builds on outputs from the previous one.

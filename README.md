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

## Note on `cnn_model.keras`

`cnn_model.keras` was found corrupted (0 bytes) and could not be restored in this
repository. A real trained model exists locally (`model_lab8.keras`, ~88 MB) but
exceeds the size this repo tracks in git, so it was not committed.

The notebook itself was never executed past the initial `%pip install` cell — none
of the data-download, model-build, training, or evaluation cells have recorded
outputs, so there are no logged accuracy/loss figures to reference either. To
regenerate the model and outputs:

```bash
pip install numpy tensorflow==2.15.0 keras==2.15.0 matplotlib==3.8.4
jupyter notebook cnn_image_classification.ipynb
```

Running the notebook top to bottom downloads the Oxford 17 Category Flower
Dataset (`https://www.robots.ox.ac.uk/~vgg/data/flowers/17/17flowers.tgz`),
trains the CNN, and saves the result as `cnn_model.keras` (originally saved as
`model_lab8.keras`).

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

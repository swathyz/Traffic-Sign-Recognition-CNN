# Traffic Sign Recognition using CNN

This project implements a Deep Learning model to identify and classify traffic signs into 43 distinct categories using the GTSRB dataset.

## 📊 Project Performance
- **Training Accuracy:** 97.30%
- **Validation Accuracy:** ~99.38%
- **Loss:** ~0.05

## 🏗️ System Architecture
The system uses a 4-layer Convolutional Neural Network (CNN) consisting of:
* **Convolutional Layers:** For spatial feature extraction.
* **Max Pooling:** For dimensionality reduction.
* **Dropout (25% & 50%):** To prevent overfitting.
* **Softmax Layer:** For final classification into 43 classes.

## 🚀 How to Run
1. Install requirements: `pip install tensorflow pandas pillow numpy`
2. Run the main script: `python traffic_sign.py`
3. Launch the GUI: `python gui.py`

## 📁 File Structure
- `traffic_sign.py`: Model training and architecture script.
- `gui.py`: Graphical User Interface for real-time prediction.
- `my_model.h5`: Pre-trained model weights.
- `Figure_0.png`: Training accuracy graph.
- `loss.png`: Training loss graph.

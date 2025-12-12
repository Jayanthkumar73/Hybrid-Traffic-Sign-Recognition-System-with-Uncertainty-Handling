# Hybrid Traffic Sign Recognition System

A deep learning-based hybrid traffic sign recognition system that combines **CNN**, **MLP**, and **ART1 (Adaptive Resonance Theory)** networks for robust and reliable traffic sign classification using the GTSRB (German Traffic Sign Recognition Benchmark) dataset.

## 📋 Overview

This project implements a hybrid approach to traffic sign recognition that leverages the strengths of multiple neural network architectures:

- **CNN (Convolutional Neural Network)**: Primary classifier for image-based feature extraction and classification
- **MLP (Multi-Layer Perceptron)**: Secondary classifier using hand-crafted features (HOG + color histograms)
- **ART1 Network**: Handles low-confidence predictions by clustering ambiguous or novel samples
- **Temperature Scaling**: Calibrates CNN confidence scores for better reliability

The system achieves high accuracy on confident predictions while gracefully handling ambiguous cases through the ART1 clustering mechanism.

## 🏗️ Architecture

```
Input Image
     │
     ├──────────────────┐
     ▼                  ▼
   CNN               MLP
(Deep Features)   (HOG + Color)
     │                  │
     ▼                  │
Temperature            │
 Scaling               │
     │                  │
     ▼                  │
Confidence Check       │
     │                  │
     ├── High Confidence ──► Final Prediction
     │
     └── Low Confidence ──► ART1 Clustering ──► Cluster Assignment
```

## 📊 Dataset

This project uses the **GTSRB (German Traffic Sign Recognition Benchmark)** dataset:

- **43 classes** of traffic signs
- Over **50,000 images** in total
- Images are resized to **32x32 pixels**

### Dataset Structure
```
GTSRB-German-Traffic-Sign/
├── Train.csv
├── Test.csv
└── Train/
    ├── 0/
    ├── 1/
    ...
    └── 42/
```

## 🔧 Requirements

```
numpy
pandas
opencv-python
matplotlib
seaborn
scikit-learn
scikit-image
tensorflow>=2.0
```

## 🚀 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/Hybrid_traffic_recognition.git
   cd Hybrid_traffic_recognition
   ```

2. **Install dependencies**
   ```bash
   pip install numpy pandas opencv-python matplotlib seaborn scikit-learn scikit-image tensorflow
   ```

3. **Download the GTSRB dataset**
   - Download from [Kaggle GTSRB Dataset](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
   - Extract to a directory and update the `DATA_DIR` path in the notebook

## 📖 Usage

### Running on Kaggle (Recommended)

1. Upload the notebook to Kaggle
2. Add the GTSRB dataset to your notebook
3. Enable GPU acceleration
4. Run all cells

### Running Locally

1. Open the notebook in Jupyter or VS Code
2. Update the `DATA_DIR` path to point to your local dataset:
   ```python
   DATA_DIR = "/path/to/your/gtsrb-german-traffic-sign"
   ```
3. Run the cells sequentially

### Quick Test Run

For a quick test with fewer epochs (to verify the pipeline works):
```python
results_quick = main_pipeline(epochs_cnn=6, epochs_mlp=4, confidence_threshold=0.80, art_vigilance=0.60)
```

### Full Training Run

For full training with optimal epochs:
```python
results = main_pipeline(epochs_cnn=40, epochs_mlp=20, confidence_threshold=0.80, art_vigilance=0.60)
```

## 🧠 Components

### 1. DataPreprocessor
- Loads and preprocesses images from CSV annotations
- Normalizes images for CNN (0-1 scaling)
- Extracts HOG features and color histograms for MLP
- Splits data into train/validation/test sets (70/15/15)

### 2. MLPClassifier
- 3 hidden layers (256 → 128 → 64 neurons)
- Batch normalization and dropout for regularization
- Uses hand-crafted features (HOG + Hue histogram)

### 3. CNNClassifier
- Deep convolutional network with 6 conv layers
- Progressive filter sizes (32 → 64 → 128)
- Data augmentation (rotation, shift, zoom)
- Automatic model checkpointing

### 4. ART1Network
- Adaptive Resonance Theory implementation
- PCA dimensionality reduction (128 components)
- Cosine similarity-based clustering
- Vigilance parameter controls cluster granularity

### 5. TemperatureScaling
- Calibrates neural network confidence scores
- Optimizes temperature parameter on validation set
- Produces more reliable probability estimates

## ⚙️ Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `IMG_SIZE` | (32, 32) | Input image dimensions |
| `NUM_CLASSES` | 43 | Number of traffic sign classes |
| `epochs_cnn` | 40 | CNN training epochs |
| `epochs_mlp` | 20 | MLP training epochs |
| `confidence_threshold` | 0.80 | Threshold for high-confidence predictions |
| `art_vigilance` | 0.60 | ART1 vigilance parameter (cluster sensitivity) |

## 📈 Output

The system provides:
- Training curves (accuracy and loss) for both CNN and MLP
- Confusion matrix visualization
- Hybrid system summary including:
  - High-confidence prediction statistics
  - Low-confidence (ART1 handled) statistics
  - Number of ART1 clusters created
- Classification report with precision, recall, and F1-score

## 📁 Project Structure

```
Hybrid_traffic_recognition/
├── notebook46cf91981d.ipynb   # Main notebook with all code
├── README.md                   # This file
├── cnn_best.h5                # Best CNN model (generated after training)
└── requirements.txt           # Python dependencies (optional)
```

## 🎯 Key Features

- **Hybrid Decision Making**: Combines multiple classifiers for robust predictions
- **Confidence-Based Routing**: High-confidence samples use CNN, low-confidence use ART1
- **Calibrated Probabilities**: Temperature scaling ensures reliable confidence scores
- **Novel Pattern Detection**: ART1 identifies and clusters unfamiliar patterns
- **Data Augmentation**: Improves generalization through image transformations
- **Early Stopping**: Prevents overfitting with patience-based training

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or feedback, please open an issue in the repository.

---

**Note**: This project was developed for educational and research purposes. For production use, additional testing and optimization may be required.

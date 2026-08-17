# Handwritten Digit Neural Network Visualizer

An interactive, browser-based neural network visualizer for handwritten digit classification (digits 0–9). Built with pure Vanilla JavaScript on the frontend and an offline Python/NumPy training pipeline.

![Architecture](https://img.shields.io/badge/Architecture-784%20%E2%86%92%2064%20%E2%86%92%2010-00f5ff?style=flat-square)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-98.48%25-00ff88?style=flat-square)
![Dependencies](https://img.shields.io/badge/Dependencies-Vanilla%20JS%20%2F%20NumPy-ff00aa?style=flat-square)

---

## Overview

This project provides an educational visual representation of how feedforward neural networks process handwritten input in real time. As you draw on the 28×28 grid, the application pre-processes your drawing, executes a forward pass through a single hidden layer, and renders neuron activations and synaptic weights simultaneously.

### Key Features
- **Real-Time Browser Inference**: Forward pass executes in pure JavaScript without external libraries or frameworks.
- **Interactive 28×28 Canvas**: Touch and mouse drawing support with configurable brush sizing.
- **MNIST-Aligned Preprocessing**: Automatic digit bounding-box scaling (20×20 target) and center-of-mass (COM) alignment for reliable classification across all digits (0–9).
- **Dynamic Layer Visualization**: Visual rendering of 64 hidden ReLU activations, output Softmax confidence arcs, and top weighted connections.
- **High Test Accuracy**: Reaches **98.48% overall test accuracy** on the 10,000-sample MNIST test dataset after retraining.

---

## Architecture & Math

The network is a 3-layer feedforward architecture:

```
[Input Layer: 784] ---> (Weights W1 + Bias b1) ---> [Hidden Layer: 64] ---> (Weights W2 + Bias b2) ---> [Output Layer: 10]
   (28x28 pixels)                                        (ReLU)                                          (Softmax)
```

1. **Input Layer ($X \in \mathbb{R}^{784}$)**: 
   Pixel intensities normalized to $[0.0, 1.0]$.
2. **Hidden Layer ($A_1 \in \mathbb{R}^{64}$)**: 
   $$Z_1 = X \cdot W_1 + b_1$$
   $$A_1 = \max(0, Z_1) \quad (\text{ReLU})$$
3. **Output Layer ($A_2 \in \mathbb{R}^{10}$)**: 
   $$Z_2 = A_1 \cdot W_2 + b_2$$
   $$A_2 = \frac{\exp(Z_2 - \max(Z_2))}{\sum \exp(Z_2 - \max(Z_2))} \quad (\text{Softmax})$$

---

## Preprocessing Pipeline

To eliminate classification discrepancies between freehand canvas drawings and standard MNIST samples:

1. **Bounding Box Crop & Rescale**: Extracts the non-zero region of the drawn digit and scales it so its largest dimension is 20 pixels while preserving aspect ratio.
2. **Center-of-Mass Alignment**: Shifts the scaled digit so its center of mass rests at the exact center $(13.5, 13.5)$ of the $28 \times 28$ grid.
3. **Gaussian Smoothing**: Applies a light $3 \times 3$ Gaussian kernel to smooth pixel edges and match anti-aliasing in standard MNIST data.

---

## Model Evaluation Results

Tested on 10,000 official MNIST test images:

- **Overall Test Accuracy**: **98.48%**

### Per-Digit Performance Matrix

| Digit | Sample Count | Correct Predictions | Accuracy |
| :---: | :---: | :---: | :---: |
| **0** | 980 | 968 | **98.78%** |
| **1** | 1135 | 1128 | **99.38%** |
| **2** | 1032 | 1017 | **98.55%** |
| **3** | 1010 | 997 | **98.71%** |
| **4** | 982 | 972 | **98.98%** |
| **5** | 892 | 868 | **97.31%** |
| **6** | 958 | 946 | **98.75%** |
| **7** | 1028 | 1014 | **98.64%** |
| **8** | 974 | 953 | **97.84%** |
| **9** | 1009 | 985 | **97.62%** |

---

## Project Structure

```
nn/
├── index.html              # Main application HTML interface
├── style.css               # Modern dark theme styles & layout
├── js/
│   ├── main.js             # Main controller and animation loop
│   ├── network.js          # NeuralNetwork class & forward pass
│   ├── canvas.js           # Drawing canvas & MNIST preprocessing
│   └── visualizer.js       # Real-time network activation renderer
├── data/
│   ├── weights.js          # Trained model weights exported for browser
│   └── weights.json        # Trained model weights in JSON format
└── train/
    ├── train_model.py      # NumPy/SciPy training script (Adam + Data Augmentation)
    └── mnist_data/         # Downloaded MNIST dataset files
```

---

## Running Locally

No build step or server environment is required.

1. Open `index.html` directly in any web browser:
   ```bash
   # Option A: Open directly in browser
   start index.html   # On Windows
   open index.html    # On macOS
   ```
2. Or serve via a simple local HTTP server:
   ```bash
   python -m http.server 8000
   # Navigate to http://localhost:8000
   ```

---

## Retraining the Model

The training script uses NumPy and SciPy with an Adam optimizer and online data augmentation (random rotation and pixel shifts):

```bash
# 1. Install prerequisites
pip install numpy scipy

# 2. Run the training pipeline
python train/train_model.py
```

This script will:
1. Download the raw MNIST dataset into `train/mnist_data/`.
2. Train the $784 \rightarrow 64 \rightarrow 10$ network using Adam optimization ($\beta_1=0.9, \beta_2=0.999$, learning rate $0.003$ with decay).
3. Apply random rotations ($\pm 10^\circ$) and shifts ($\pm 1.5\text{px}$) during training.
4. Output test accuracy and confusion matrix evaluation.
5. Export parameters directly to `data/weights.json` and `data/weights.js`.

---

## Technologies Used

- **Frontend**: Vanilla HTML5, CSS3, JavaScript (ES6+), Google Fonts (Space Grotesk & JetBrains Mono)
- **Backend / Machine Learning**: Python 3, NumPy, SciPy

---

## License & Attribution

This project is licensed under the [MIT License](LICENSE). Retrained and enhanced implementation built upon foundational handwritten digit classification principles.

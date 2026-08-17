# MNIST-NeuralVision

Interactive handwritten digit recognition using a neural network trained on MNIST, with real-time predictions and neural-network visualization.

## Architecture

`784 → 64 → 10` → ReLU → Softmax

## Project Structure

```text
MNIST-NeuralVision/
├── index.html
├── style.css
├── js/
│   ├── main.js
│   ├── network.js
│   ├── canvas.js
│   └── visualizer.js
├── data/
│   ├── weights.js
│   └── weights.json
└── train/
    └── train_model.py
```

## Tech Stack

HTML • CSS • Vanilla JavaScript • Python • NumPy • SciPy • MNIST

## Run

Open `index.html` directly in your browser or run:
<br>
`python -m http.server 8000`

## License

This project is released under the MIT License.

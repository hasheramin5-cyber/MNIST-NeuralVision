# Contributing Guidelines

Thank you for your interest in contributing to the **Handwritten Digit Neural Visualizer**! This project is intentionally lightweight and dependency-free.

---

## Core Principles

1. **No Frameworks or Heavy Build Steps**: The application must run statically in any modern browser by opening `index.html`. Do not introduce React, Vue, Webpack, Vite, or npm packages.
2. **Vanilla JavaScript Execution**: Keep the frontend logic in plain Vanilla JS using clean ES6+ classes (`NeuralNetwork`, `DrawingCanvas`, `NetworkVisualizer`).
3. **Reproducible Python Training**: Machine learning changes should remain within `train/train_model.py` using NumPy and SciPy.

---

## Workflow for Contributions

1. **Fork & Branch**: Create a feature branch for your changes (`git checkout -b feature/my-improvement`).
2. **Local Testing**:
   - Test frontend changes by opening `index.html` in your browser.
   - Test touch and mouse drawing interactions.
3. **Model Retraining**:
   - If updating `train/train_model.py`, execute the training script:
     ```bash
     python train/train_model.py
     ```
   - Verify that test accuracy remains high (>98%) and check the per-digit evaluation matrix.
   - Ensure updated parameters are written to `data/weights.js` and `data/weights.json`.
4. **Code Quality**: Keep functions modular, document mathematical equations (ReLU, Softmax, affine transforms), and maintain standard 4-space indentation.

---

## Feature Suggestions

- Touch gesture optimizations for tablet/mobile devices.
- Visualizer enhancements (e.g. saliency maps or heatmaps).
- Accessibility and high-contrast theme toggles.

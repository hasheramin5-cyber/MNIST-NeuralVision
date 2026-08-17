#!/usr/bin/env python3
"""
Train a 784 -> 64 -> 10 neural network on MNIST with Adam optimizer,
data augmentation, and confusion matrix evaluation.
Exports trained weights to both data/weights.json and data/weights.js.
"""
import numpy as np
import gzip
import struct
import json
import os
import urllib.request
from scipy.ndimage import shift, rotate

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MNIST_DIR = os.path.join(SCRIPT_DIR, 'mnist_data')
DATA_DIR = os.path.join(SCRIPT_DIR, '..', 'data')
WEIGHTS_JSON_PATH = os.path.join(DATA_DIR, 'weights.json')
WEIGHTS_JS_PATH = os.path.join(DATA_DIR, 'weights.js')

os.makedirs(MNIST_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

URLS = {
    'train_images': 'https://github.com/golbin/TensorFlow-MNIST/raw/master/mnist/data/train-images-idx3-ubyte.gz',
    'train_labels': 'https://github.com/golbin/TensorFlow-MNIST/raw/master/mnist/data/train-labels-idx1-ubyte.gz',
    'test_images': 'https://github.com/golbin/TensorFlow-MNIST/raw/master/mnist/data/t10k-images-idx3-ubyte.gz',
    'test_labels': 'https://github.com/golbin/TensorFlow-MNIST/raw/master/mnist/data/t10k-labels-idx1-ubyte.gz',
}


def download_mnist():
    for name, url in URLS.items():
        path = os.path.join(MNIST_DIR, f'{name}.gz')
        if not os.path.exists(path):
            print(f'Downloading {name}...')
            try:
                urllib.request.urlretrieve(url, path)
            except Exception as e:
                print(f'Failed to download {name}: {e}')
                return False
    return True


def load_images(path):
    with gzip.open(path, 'rb') as f:
        magic, num, rows, cols = struct.unpack('>IIII', f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.reshape(num, rows * cols).astype(np.float32) / 255.0


def load_labels(path):
    with gzip.open(path, 'rb') as f:
        magic, num = struct.unpack('>II', f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8)


def augment_batch(X_batch):
    """Apply random translation and rotation to a batch of 28x28 images."""
    batch_size = X_batch.shape[0]
    augmented = np.empty_like(X_batch)
    for i in range(batch_size):
        img = X_batch[i].reshape(28, 28)
        # 70% chance of augmentation
        if np.random.rand() < 0.7:
            angle = np.random.uniform(-10, 10)
            dx = np.random.uniform(-1.5, 1.5)
            dy = np.random.uniform(-1.5, 1.5)
            img = rotate(img, angle, reshape=False, order=1, mode='constant', cval=0.0)
            img = shift(img, (dy, dx), order=1, mode='constant', cval=0.0)
            img = np.clip(img, 0.0, 1.0)
        augmented[i] = img.flatten()
    return augmented


class SimpleNN:
    def __init__(self, input_size=784, hidden_size=64, output_size=10):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # He initialization for ReLU
        self.W1 = np.random.randn(input_size, hidden_size).astype(np.float32) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros(hidden_size, dtype=np.float32)
        # Xavier/He initialization for output
        self.W2 = np.random.randn(hidden_size, output_size).astype(np.float32) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros(output_size, dtype=np.float32)

        # Adam momentum & variance terms
        self.m_W1 = np.zeros_like(self.W1)
        self.v_W1 = np.zeros_like(self.W1)
        self.m_b1 = np.zeros_like(self.b1)
        self.v_b1 = np.zeros_like(self.b1)

        self.m_W2 = np.zeros_like(self.W2)
        self.v_W2 = np.zeros_like(self.W2)
        self.m_b2 = np.zeros_like(self.b2)
        self.v_b2 = np.zeros_like(self.b2)

        self.t = 0

    def relu(self, x):
        return np.maximum(0, x)

    def softmax(self, x):
        e = np.exp(x - np.max(x, axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = self.softmax(self.z2)
        return self.a2

    def backward(self, X, y_onehot, lr=0.002, beta1=0.9, beta2=0.999, eps=1e-8):
        m = X.shape[0]
        dz2 = self.a2 - y_onehot
        dW2 = (self.a1.T @ dz2) / m
        db2 = dz2.mean(axis=0)

        da1 = dz2 @ self.W2.T
        dz1 = da1 * (self.z1 > 0).astype(np.float32)
        dW1 = (X.T @ dz1) / m
        db1 = dz1.mean(axis=0)

        self.t += 1

        # Adam update W1, b1
        self.m_W1 = beta1 * self.m_W1 + (1 - beta1) * dW1
        self.v_W1 = beta2 * self.v_W1 + (1 - beta2) * (dW1 ** 2)
        m1_hat = self.m_W1 / (1 - beta1 ** self.t)
        v1_hat = self.v_W1 / (1 - beta2 ** self.t)
        self.W1 -= lr * m1_hat / (np.sqrt(v1_hat) + eps)

        self.m_b1 = beta1 * self.m_b1 + (1 - beta1) * db1
        self.v_b1 = beta2 * self.v_b1 + (1 - beta2) * (db1 ** 2)
        mb1_hat = self.m_b1 / (1 - beta1 ** self.t)
        vb1_hat = self.v_b1 / (1 - beta2 ** self.t)
        self.b1 -= lr * mb1_hat / (np.sqrt(vb1_hat) + eps)

        # Adam update W2, b2
        self.m_W2 = beta1 * self.m_W2 + (1 - beta1) * dW2
        self.v_W2 = beta2 * self.v_W2 + (1 - beta2) * (dW2 ** 2)
        m2_hat = self.m_W2 / (1 - beta1 ** self.t)
        v2_hat = self.v_W2 / (1 - beta2 ** self.t)
        self.W2 -= lr * m2_hat / (np.sqrt(v2_hat) + eps)

        self.m_b2 = beta1 * self.m_b2 + (1 - beta1) * db2
        self.v_b2 = beta2 * self.v_b2 + (1 - beta2) * (db2 ** 2)
        mb2_hat = self.m_b2 / (1 - beta1 ** self.t)
        vb2_hat = self.v_b2 / (1 - beta2 ** self.t)
        self.b2 -= lr * mb2_hat / (np.sqrt(vb2_hat) + eps)

    def train(self, X_train, y_train, X_test, y_test, epochs=25, batch_size=128, lr=0.003):
        m = X_train.shape[0]
        y_onehot = np.eye(10)[y_train]
        best_acc = 0.0

        for epoch in range(epochs):
            idx = np.random.permutation(m)
            X_shuffled = X_train[idx]
            y_shuffled = y_onehot[idx]

            for i in range(0, m, batch_size):
                X_batch = X_shuffled[i:i + batch_size]
                y_batch = y_shuffled[i:i + batch_size]

                # Augment batch online
                X_aug = augment_batch(X_batch)

                self.forward(X_aug)
                self.backward(X_aug, y_batch, lr=lr)

            # Decay learning rate gradually
            lr *= 0.96

            # Evaluate on test set
            preds = self.forward(X_test).argmax(axis=1)
            acc = (preds == y_test).mean()
            if acc > best_acc:
                best_acc = acc
            print(f'Epoch {epoch + 1:2d}/{epochs} - Test Accuracy: {acc * 100:.2f}% (Best: {best_acc * 100:.2f}%)')

        return best_acc

    def evaluate_detailed(self, X_test, y_test):
        preds = self.forward(X_test).argmax(axis=1)
        cm = np.zeros((10, 10), dtype=int)
        for true_label, pred_label in zip(y_test, preds):
            cm[true_label, pred_label] += 1

        print("\n--- Per-Digit Accuracy & Confusion Matrix ---")
        print("Digit | Count | Correct | Accuracy")
        print("-----------------------------------")
        for digit in range(10):
            total = (y_test == digit).sum()
            correct = cm[digit, digit]
            acc = correct / total if total > 0 else 0.0
            print(f"  {digit}   | {total:5d} |  {correct:5d}  | {acc * 100:6.2f}%")
        print("\nConfusion Matrix (Rows: True, Cols: Predicted):")
        print("   " + " ".join([f"{d:5d}" for d in range(10)]))
        for d in range(10):
            row_str = " ".join([f"{cm[d, p]:5d}" for p in range(10)])
            print(f"{d} [{row_str}]")

        overall_acc = (preds == y_test).mean()
        print(f"\nOverall Test Accuracy: {overall_acc * 100:.2f}%\n")
        return overall_acc

    def export_weights(self, json_path, js_path):
        def to_list(arr, decimals=4):
            return np.round(arr, decimals).tolist()

        weights = {
            'W1': to_list(self.W1),
            'b1': to_list(self.b1),
            'W2': to_list(self.W2),
            'b2': to_list(self.b2),
            'architecture': [784, 64, 10],
        }

        # Export JSON
        with open(json_path, 'w') as f:
            json.dump(weights, f)

        # Export JS
        with open(js_path, 'w') as f:
            f.write(f"const PRETRAINED_WEIGHTS = {json.dumps(weights)};\n")

        size_mb = os.path.getsize(json_path) / (1024 * 1024)
        print(f'Weights successfully saved to:\n  - {json_path} ({size_mb:.2f} MB)\n  - {js_path}')


if __name__ == '__main__':
    np.random.seed(42)

    success = download_mnist()
    if not success:
        raise RuntimeError("MNIST dataset download failed.")

    print("Loading MNIST data...")
    X_train = load_images(os.path.join(MNIST_DIR, 'train_images.gz'))
    y_train = load_labels(os.path.join(MNIST_DIR, 'train_labels.gz'))
    X_test = load_images(os.path.join(MNIST_DIR, 'test_images.gz'))
    y_test = load_labels(os.path.join(MNIST_DIR, 'test_labels.gz'))
    print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

    nn = SimpleNN(784, 64, 10)
    print("\nStarting model training with data augmentation & Adam optimizer...")
    final_acc = nn.train(X_train, y_train, X_test, y_test, epochs=25, batch_size=128, lr=0.003)

    # Detailed evaluation
    nn.evaluate_detailed(X_test, y_test)

    # Save weights to weights.json and weights.js
    nn.export_weights(WEIGHTS_JSON_PATH, WEIGHTS_JS_PATH)
    print("Training pipeline completed!")

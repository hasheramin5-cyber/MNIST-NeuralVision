/**
 * Lightweight 784 -> 64 -> 10 Feedforward Neural Network classifier.
 * Computes forward pass in pure JavaScript without external dependencies.
 */
class NeuralNetwork {
    constructor() {
        this.loaded = false;
        this.W1 = null;
        this.b1 = null;
        this.W2 = null;
        this.b2 = null;
        this.hiddenActivations = new Float32Array(64);
        this.outputActivations = new Float32Array(10);
    }

    /**
     * Load weights from global PRETRAINED_WEIGHTS script variable.
     */
    loadWeights() {
        if (typeof PRETRAINED_WEIGHTS === 'undefined') {
            console.error('PRETRAINED_WEIGHTS not found. Ensure weights.js is included.');
            return false;
        }
        const data = PRETRAINED_WEIGHTS;
        this.W1 = data.W1;
        this.b1 = data.b1;
        this.W2 = data.W2;
        this.b2 = data.b2;
        this.loaded = true;
        return true;
    }

    /**
     * Perform forward inference: Input (784) -> Hidden (64, ReLU) -> Output (10, Softmax).
     * @param {Float32Array|Array} pixels 784 normalized pixel values (0.0 to 1.0)
     * @returns {Float32Array} Output probabilities for digits 0-9
     */
    forward(pixels) {
        if (!this.loaded || !pixels || pixels.length < 784) return this.outputActivations;

        // Hidden Layer (784 -> 64) with Rectified Linear Unit (ReLU) activation
        const hidden = new Float32Array(64);
        for (let j = 0; j < 64; j++) {
            let sum = this.b1[j];
            for (let i = 0; i < 784; i++) {
                sum += pixels[i] * this.W1[i][j];
            }
            hidden[j] = Math.max(0, sum); // ReLU activation
        }
        this.hiddenActivations = hidden;

        // Output Layer (64 -> 10)
        const output = new Float32Array(10);
        let maxVal = -Infinity;
        for (let j = 0; j < 10; j++) {
            let sum = this.b2[j];
            for (let i = 0; i < 64; i++) {
                sum += hidden[i] * this.W2[i][j];
            }
            output[j] = sum;
            if (sum > maxVal) maxVal = sum;
        }

        // Numerically stable Softmax activation
        let expSum = 0;
        for (let j = 0; j < 10; j++) {
            output[j] = Math.exp(output[j] - maxVal);
            expSum += output[j];
        }
        for (let j = 0; j < 10; j++) {
            output[j] = expSum > 0 ? output[j] / expSum : 0;
        }
        this.outputActivations = output;

        return output;
    }

    /**
     * Return highest probability digit and confidence score.
     */
    getPrediction() {
        let maxIdx = 0;
        let maxVal = this.outputActivations[0];
        for (let i = 1; i < 10; i++) {
            if (this.outputActivations[i] > maxVal) {
                maxVal = this.outputActivations[i];
                maxIdx = i;
            }
        }
        return { digit: maxIdx, confidence: maxVal };
    }
}


(function () {
    const network = new NeuralNetwork();
    const drawingCanvas = new DrawingCanvas(document.getElementById('drawing-canvas'));
    const visualizer = new NetworkVisualizer(document.getElementById('network-canvas'));

    // UI elements
    const outputGrid = document.getElementById('output-grid');
    const outputCards = outputGrid.querySelectorAll('.output-card');
    const btnClear = document.getElementById('btn-clear');
    const brushSlider = document.getElementById('brush-size');
    const brushSizeVal = document.getElementById('brush-size-val');
    const topDigitEl = document.getElementById('top-digit');
    const topConfEl = document.getElementById('top-confidence');

    // Load pretrained weights
    network.loadWeights();
    visualizer.setWeights(network);

    /**
     * Update output grid cards and top prediction spotlight.
     */
    function updateOutputDisplay(activations) {
        let maxIdx = 0;
        let maxVal = 0;
        for (let i = 0; i < 10; i++) {
            if (activations[i] > maxVal) {
                maxVal = activations[i];
                maxIdx = i;
            }
        }

        const topConfidencePct = (maxVal * 100).toFixed(1);

        if (maxVal > 0.05 && !drawingCanvas.isEmpty()) {
            topDigitEl.textContent = String(maxIdx);
            topConfEl.textContent = `${topConfidencePct}%`;
        } else {
            topDigitEl.textContent = '—';
            topConfEl.textContent = '0.0%';
        }

        outputCards.forEach((card) => {
            const digit = parseInt(card.dataset.digit, 10);
            const confidence = activations[digit] || 0;
            const pct = (confidence * 100).toFixed(1);

            const fillEl = card.querySelector('.confidence-fill');
            const valEl = card.querySelector('.confidence-value');

            if (fillEl) fillEl.style.width = `${pct}%`;
            if (valEl) valEl.textContent = `${pct}%`;

            if (digit === maxIdx && maxVal > 0.05 && !drawingCanvas.isEmpty()) {
                card.classList.add('winner');
            } else {
                card.classList.remove('winner');
            }
        });
    }

    /**
     * Reset prediction display to zero state.
     */
    function resetOutputDisplay() {
        topDigitEl.textContent = '—';
        topConfEl.textContent = '0.0%';
        outputCards.forEach((card) => {
            const fillEl = card.querySelector('.confidence-fill');
            const valEl = card.querySelector('.confidence-value');
            if (fillEl) fillEl.style.width = '0%';
            if (valEl) valEl.textContent = '0.0%';
            card.classList.remove('winner');
        });
    }

    // Clear button event
    btnClear.addEventListener('click', () => {
        drawingCanvas.clear();
        network.hiddenActivations.fill(0);
        network.outputActivations.fill(0);
        visualizer.update(network.hiddenActivations, network.outputActivations);
        resetOutputDisplay();
    });

    // Brush size slider event
    brushSlider.addEventListener('input', (e) => {
        const val = parseFloat(e.target.value);
        drawingCanvas.setBrushSize(val);
        if (brushSizeVal) {
            brushSizeVal.textContent = `${val.toFixed(1)}px`;
        }
    });

    // Animation & inference render loop
    function animate() {
        if (drawingCanvas.dirty) {
            drawingCanvas.dirty = false;
            drawingCanvas.render();

            if (!drawingCanvas.isEmpty() && network.loaded) {
                const pixels = drawingCanvas.getPixels();
                network.forward(pixels);
                updateOutputDisplay(network.outputActivations);
                visualizer.update(network.hiddenActivations, network.outputActivations);
            } else if (drawingCanvas.isEmpty()) {
                resetOutputDisplay();
                network.hiddenActivations.fill(0);
                network.outputActivations.fill(0);
                visualizer.update(network.hiddenActivations, network.outputActivations);
            }
        }

        visualizer.render();
        requestAnimationFrame(animate);
    }

    animate();
})();


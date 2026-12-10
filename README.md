# Uncertainty Quantification and Adaptive Calibration in Deep Neural Networks Under Distribution Shift

When a neural network trained on clean images encounters noisier inputs, does a temperature fitted on clean data still improve its probability estimates? This CPU-only pilot establishes a baseline for testing adaptive calibration.

## Research program

Start with the [roadmap](docs/ROADMAP.md), [scientific protocol](docs/PROTOCOL.md), and [literature map](docs/LITERATURE.md). The existing Digits experiment is exploratory. The confirmatory benchmark and adaptive algorithm are planned.

## Run the baseline

Use Python 3.11 or newer. The scikit-learn Digits dataset ships with the package.

```bash
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install -r requirements.txt
python experiment.py --seeds 42 43 44 --output results/baseline.csv
```

## Experiment

- Train a two-hidden-layer MLP on a stratified 60% split. Set aside 20% for calibration and 20% for testing.
- Fit a single positive temperature by minimizing negative log-likelihood on the clean calibration split.
- Evaluate the raw and scaled predictions on the same test images at five Gaussian noise levels. Reuse the same noise draws across levels within a seed to pair comparisons. Clip perturbed pixels to the original normalized range.
- Use negative log-likelihood as the primary metric. Also report multiclass Brier score (sum over classes), top-label expected calibration error (15 equal-width bins), and accuracy. Positive scalar temperature scaling preserves the ordering of class scores.

See the [pilot results](PILOT_RESULTS.md) for the three-seed summary.

## Adaptive calibration follow-up

Test whether a calibrator fitted on separate development corruptions can select a temperature for an unlabeled target batch from its prediction statistics. Specify the features, batch size, and tuning protocol on development data. Hold out corruption types from development for the final comparison against the clean-temperature baseline. Keep test labels for evaluation and use a larger image benchmark before drawing research conclusions.

## References

- Guo et al. (2017). [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html).
- Ovadia et al. (2019). [Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift](https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html).

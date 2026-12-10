# CIFAR-10 development comparison

Run from the repository root with the pinned requirements and Python 3.12:

```sh
python -m studies.cifar_development /path/to/cifar-10-python.tar.gz
```

The study verified the Python archive MD5 and all five training-batch hashes. Source bytes were obtained from the [MIT Open Learning mirror](https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python) and matched the [torchvision archive identifier](https://github.com/pytorch/vision/blob/main/torchvision/datasets/cifar.py). Observed archive SHA-256: `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`. Only training batches are deserialized. No official test image, test label or CIFAR-10-C file enters the experiment.

## Split record

[Packed IDs](../../manifests/cifar10/ids.npz) store one role per original training ID (0=train, 1=calibration, 2=development). For each role, recover its sorted IDs with NumPy flatnonzero. The independent test permutation stores the future context IDs in the first 2,000 positions and query IDs in the remaining 8,000. [Hashes and counts](../../manifests/cifar10/splits.json) use little-endian int32 ID bytes. We verified exhaustive coverage, disjointness and lossless decoding.

## Model and comparison

One CPU MLP, hidden widths 128 and 64, trained on 40,000 examples using seed 17. Inputs are 8×8 RGB block means. Training reached the fixed 40-epoch cap with a convergence warning. This limited-capacity engineering study took about 18 seconds end to end using two numerical-library threads. The planned CIFAR-stem ResNet-18 has a separate compute and replication requirement.

Use 5,000 calibration IDs for all six labeled Gaussian noise levels (0 to 0.5). Fit positive inverse temperatures in [0.05, 20]. Pooled TS fits one temperature over the combined library; SAC selects one level by proximity in mean top confidence. A separate 5,000-ID development split supplies a 1,000-image context pool and 4,000 fixed scoring images. Each of 20 context samples contains nested subsets of 16, 32, 128 and 512. All methods share the same queries and model. Blur sigma is in original image pixels. This run covers noise-to-blur transfer only.

| Blur sigma | Source TS NLL | Pooled TS NLL | SAC NLL | Query accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1.352338 | 1.353572 | 1.352412 | 52.90% |
| 1 | 1.356265 | 1.358237 | 1.356473 | 52.48% |
| 2 | 1.406535 | 1.408566 | 1.407364 | 50.35% |

NLL is averaged over 20 contexts at size 128. SAC slightly improves on pooling throughout these three conditions; clean-source TS has the lowest mean loss in each. No statistical superiority claim follows from one trained model and shared queries.

## Verification

[All 720 result rows](development.csv) include accuracy, NLL, Brier score and ECE. Two local runs produced byte-identical CSVs (SHA-256 `2472c9fc807664ab5d95b208b0bb19861d87ad25cf9628b7a2df98a55a3ee36b`). Rank-preserving accuracy agreed across methods in all comparisons. The runner writes weight arrays, full ID files and results under `results/cifar_dev/`. The observed weight archive SHA-256 was `fd0f61a5d644e26e4c7d5263b1b62def1227dda9794d26b0b806eecbcefa6713`. For inference, apply affine transforms and ReLU at the two hidden layers, then softmax over the final affine outputs; classes are ordered 0 through 9.

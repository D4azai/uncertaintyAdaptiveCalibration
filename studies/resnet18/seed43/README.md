# Replicating the confidence mismatch across initializations

## Does confidence identify a shift that damages accuracy?

We trained two CIFAR-10 ResNet-18 classifiers for six epochs with the same examples in the same order. Only the initialization changed. The protocol identified Gaussian noise (standard deviation 0.30) as the primary shift before scoring seed 43. Recurrence required a mean confidence change within five percentage points of clean calibration confidence and a clean-to-shifted accuracy drop of at least twenty points. Strong blur (standard deviation 2) was secondary.

| Shift | Seed | Confidence, clean / shifted | Accuracy, clean / shifted | Clean selections | Excess NLL (nats) |
|:---|---:|:---|:---|---:|---:|
| Noise | 29 | 82.7% / 85.5% | 77.3% / 10.9% | 20/20 | +1.379 |
| Noise | 43 | 82.9% / 74.0% | 76.4% / 13.7% | 5/20 | +0.375 |
| Blur | 29 | 82.7% / 56.8% | 77.3% / 21.9% | 0/20 | -0.001 |
| Blur | 43 | 82.9% / 54.4% | 76.4% / 21.7% | 0/20 | -0.022 |

Confidence compares 1,000 clean calibration images with 512 shifted context-pool images. Accuracy uses the same 488 query images before and after corruption. Each of 20 overlapping draws supplies 128 unlabeled context images. A clean selection means that the SAC selector chose the clean surrogate. Excess NLL is SAC minus pooled temperature scaling, with positive values favoring pooling. Both methods use the same surrogate library within each comparison.

## Interpretation

Seed 43 fell outside the primary criterion. Mean confidence changed by -8.9 percentage points and accuracy fell by 62.7 points. Comparing clean and noisy versions of the same 512 context images, confidence changed by -9.3 points. SAC and pooled scaling gave mean query NLLs of 3.257 and 2.882 nats, respectively. The SAC excess NLL was +0.375 nats per query (paired 95% bootstrap interval +0.349 to +0.401). Its change relative to seed 29 was -1.004 nats (paired interval -1.066 to -0.938).

Intervals resample the 488 query images, conditional on both fitted networks, contexts and corruption realizations. The two initializations share a development sample and a short training budget. Generalization across datasets, corruption families and training trajectories remains open.

[Protocol, frozen predictions, scores and paired comparison](https://github.com/D4azai/uncertaintyAdaptiveCalibration/tree/main/studies/resnet18/seed43)

## Reproduce

From the repository root, supply the verified CIFAR-10 Python archive and run the following commands. The last command requires the archived scores, run manifests and logits from both seeds.

```sh
python -m studies.resnet_development cifar.tar.gz --init-seed 43 --epochs 6 --snapshot-epochs 2 --output results/seed43 --recovery-file results/seed43/last-step.pt
python -m studies.compare_initializations cifar.tar.gz studies/resnet18/longer-training/epoch-6 studies/resnet18/seed43/epoch-6 --output comparison.csv
```

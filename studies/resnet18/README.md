# ResNet-18 cross-family development pilot

## Decision and scope

Check whether selecting a surrogate by unlabeled mean top confidence improves on pooling a matched surrogate library. This one-epoch run trains all 11,173,962 parameters on the verified 40,000-image split. One checkpoint, two synthetic shift families and 488 shared query images support mechanism inspection. The official test set and CIFAR-10-C were excluded. The run does not validate the candidate learned calibrator.

The CIFAR stem uses a 3×3 stride-one convolution; four stages use widths 64/128/256/512 and two residual blocks each. Seed 17, unaugmented inputs in [0,1], batch size 64, fixed SGD learning rate 0.03, momentum 0.9 and weight decay 0.0005. The epoch took 494.7 seconds using four CPU threads. Model training, subset sizes and simplified corruption library were engineering choices for a development run.

## Paired results

Mean query NLL in nats over 20 draws of 128 context images, lower is better. Δ is SAC minus pooled. Intervals are exploratory percentile intervals over 2,000 paired query-ID bootstrap draws, conditional on this classifier and these contexts.

| Surrogate → target | Target severity | Clean TS | Pooled TS | SAC | Δ [conditional 95% interval] |
| --- | ---: | ---: | ---: | ---: | --- |
| Noise → blur | Clean | 1.348 | 1.693 | 1.348 | −0.345 [−0.398, −0.295] |
| Noise → blur | σ=1 pixel | 1.911 | 1.939 | 1.911 | −0.028 [−0.095, 0.036] |
| Noise → blur | σ=2 pixels | 2.823 | 2.239 | 2.823 | +0.584 [0.487, 0.679] |
| Blur → noise | Clean | 1.348 | 1.505 | 1.585 | +0.081 [0.073, 0.088] |
| Blur → noise | σ=0.15 | 2.698 | 2.134 | 2.698 | +0.564 [0.494, 0.635] |
| Blur → noise | σ=0.30 | 3.683 | 2.576 | 3.683 | +1.107 [1.028, 1.183] |

On clean development images the classifier reached 51.4% accuracy. Under strong noise its context pool had mean top confidence 0.878, above every value in the blur surrogate library (0.515–0.573). Even the closest available match was distant. In the opposite direction, strong blur had mean top confidence 0.562, close to the clean surrogate's 0.573. Query accuracy nevertheless fell to 16.6%. The selector chose the clean temperature in every strong-shift context in both directions. Inspect extrapolation distance and similar-confidence failure cases separately on future checkpoints. The second case shows why a distance threshold alone could miss failures. Avoid choosing its threshold on these query results.

Each role uses a fixed subset of 100 examples per class (1,000 calibration, 1,000 development). The development subset splits into 512 context-pool and 488 query images by seeded permutation. Twenty draws per size reuse the same queries and nested contexts of 16/32/128. Noise uses additive Gaussian perturbations clipped to [0,1], blur uses a Gaussian spatial filter. Each library includes its clean condition and two severities. Different libraries give different pooled temperatures even on the shared clean query set. Changes in architecture, fit, sample counts and corruption library preclude a causal comparison to the preceding MLP experiment.

## Reproduce or audit

With the repository requirements installed, add the CPU PyTorch build used here and run from the repository root. Substitute the local path to the verified CIFAR archive.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m studies.resnet_development /path/to/cifar-10-python.tar.gz
python -m studies.summarize_resnet /path/to/cifar-10-python.tar.gz results/resnet_development
```

To reproduce the paired summary directly from this directory’s committed logits and score table, pass `studies/resnet18` as the last argument to the summary command. The audit checks disjoint identities, refits temperatures and checks the selection rule across all 1,080 rows. For context size 128 it independently calculates per-image log losses and accuracy. Reloading the stored checkpoint reproduced the first 64 clean development logits exactly on the same CPU host.

| File | Contents |
| --- | --- |
| [logits.npz](logits.npz) | Calibration and development IDs and frozen class scores by condition |
| [scores.csv](scores.csv) | Every context, chosen surrogate, temperature and four metrics |
| [summary.csv](summary.csv) | Paired summary with raw NLL, accuracy and conditional intervals |
| [run.json](run.json) | Training loss, model size, hardware type, software version and epoch time |

Checkpoint SHA-256: `8e4c57a399c9c5407d945a82add279b2d2886299aa6d248dc619c28476d40659`. Logits SHA-256: `1ba718101fbec9a2220ab6162ca6caef1ead12ea0a99550926e1dcd1a3627142`. The training command writes the checkpoint as `weights.pt`. Recheck the observed patterns on adequately trained classifiers and independent seeds before opening the confirmatory evaluation.

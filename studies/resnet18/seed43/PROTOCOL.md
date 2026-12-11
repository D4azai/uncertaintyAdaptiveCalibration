# Independent-initialization replication at six epochs

Before looking at the new outputs, repeat the [seed-29 study](../longer-training/PROTOCOL.md) with initialization seed 43. The training archive, split manifest, SGD settings, minibatch order (seed 17), input precision, CPU thread count, development IDs, surrogate library, corruption draws and context permutations stay fixed. The unit varied here is the initialization. Shared images and corruption draws preclude an independent dataset replication.

## Decision rule

The primary outcome uses the six-epoch checkpoint, strong Gaussian noise (pixel sigma 0.30) and the blur surrogate library. Call the mismatch replicated in this initialization if both conditions hold on the same definitions as seed 29:

1. The absolute difference between mean top confidence on the 512 noisy context images and on the 1,000 clean calibration images is at most 0.05.
2. Accuracy on the 488 scoring images decreases by at least 0.20 from clean to noisy versions.

Show both continuous components even if the binary criterion fails. Report same-image context confidence shift separately. At context size 128, record clean surrogate selections out of 20, adaptive and pooled NLL, and the paired NLL penalty. Secondary outcomes are strong blur, the other severities and context sizes, and the privileged labeled-context temperature diagnostic. Anchor NLL comparisons to the two six-epoch checkpoints. Conditional intervals resample the common query IDs jointly, with 2,000 draws and seed 53; they exclude model-training and domain variation. Epoch two is a saved development checkpoint, with no role in altering the six-epoch run. No retuning or official test-set evaluation.

## Run

```sh
python -m studies.resnet_development /path/to/cifar-10-python.tar.gz --init-seed 43 --epochs 6 --snapshot-epochs 2 --output results/seed43 --recovery-file results/seed43/last-step.pt
```

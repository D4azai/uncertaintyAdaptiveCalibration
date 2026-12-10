# Longer-training development checkpoint

**Question.** At epoch 2, strong-noise context images had mean confidence close to clean calibration images even though query accuracy was much lower. Does that joint observation recur at epoch 6 on the same trajectory?

## Frozen design

Replay the seed-29 ResNet-18 for six complete epochs (240,000 training-image presentations). The saved epoch-2 weights lack optimizer momentum. Replay from initialization to preserve SGD momentum, minibatch order and BatchNorm history. Compare the replayed epoch-2 model and logits against the previously archived checkpoint before interpreting epoch 6. Save the new optimizer state alongside the weights. Keep all image IDs, contexts, optimizer settings, precision and corruption fields from the previous two-epoch run. No early stopping, model selection or hyperparameter search.

Primary condition: blur surrogate library, strong additive Gaussian noise (sigma 0.30) on deployment images. Secondary condition: noise library, strong blur (sigma 2 pixels). Also publish the full six-condition, three-size evaluation. Primary context size is 128 with 20 overlapping draws, using the fixed 512-image context pool and 488 separate queries.

For each checkpoint report the signed difference between mean top confidence on the 512 corrupted context images and the 1,000 clean calibration images, and the paired loss of accuracy on the 488 queries (clean minus corrupted). For descriptive tracking call the earlier pattern present when the absolute confidence difference is at most five percentage points and accuracy drops by at least twenty percentage points. These operational cutoffs were chosen after the epoch-2 pilot; publish continuous estimates regardless of which side they fall on. Check the same-image clean-to-corrupted confidence difference on the context pool as a sensitivity analysis.

Record the number of clean selections and the paired query NLL difference (SAC minus pooled). For each condition, average per-query losses over context draws. Compute the change in that NLL difference from epoch 2 to epoch 6 on common query IDs. Give a 95% percentile interval over 2,000 paired query-ID bootstrap resamples with seed 53, conditioning on training and context draws. Positive differences at one checkpoint favor pooled TS. As a separate diagnostic fit a scalar temperature using each context's labels and evaluate on disjoint queries. This diagnostic has privileged information; a finite-context fit provides an empirical reference, with no upper-bound guarantee.

This is a within-seed development result. Six epochs do not establish convergence. Keep official test and CIFAR-10-C outcomes sealed.

## Commands

```sh
python -m studies.resnet_development /path/to/cifar-10-python.tar.gz --init-seed 29 --epochs 6 --snapshot-epochs 2 --output results/longer29
python -m studies.summarize_resnet /path/to/cifar-10-python.tar.gz results/longer29/epoch-6
```

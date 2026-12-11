# Confidence mismatch after six epochs

[Protocol](PROTOCOL.md) · [Paired results](comparison.csv) · [All conditions](epoch-6/summary.csv) · [Research note](../../../docs/notes/six-epoch-typst.pdf)

The primary strong-noise condition met the prespecified development criterion at epoch six. Relative to clean, confidence increased 2.75 percentage points and query accuracy dropped 66.39 points. Matching clean and corrupted versions of the same context images gave a similar confidence increase of 3.17 points. Strong blur showed a different pattern: mean confidence decreased 25.94 points and accuracy dropped 55.33 points.

| Strong noise | Epoch 2 | Epoch 6 |
| --- | ---: | ---: |
| Mean confidence, clean calibration / shifted context | 67.2% / 67.8% | 82.7% / 85.5% |
| Accuracy, clean / shifted queries | 61.5% / 16.4% | 77.3% / 10.9% |
| Clean surrogate selections, 128-image context | 20/20 | 20/20 |
| SAC / pooled NLL | 4.822 / 3.044 | 4.428 / 3.049 |
| Labeled-context diagnostic NLL | 2.276 | 2.282 |

The strong-noise NLL penalty for SAC versus pooling was +1.379 nats at epoch six (conditional 95% interval +1.293 to +1.461). The paired change from epoch two was −0.399 [−0.577, −0.220]. The confidence mismatch became more consequential for classification accuracy even while the NLL penalty against pooling decreased. For strong blur the epoch-six penalty was −0.0006 [−0.0088, +0.0074]. The contexts overlap; these intervals resample the 488 shared query IDs and condition on the realized contexts and training trajectory.

The privileged diagnostic fits a separate temperature on the labels of each context and scores disjoint queries. Its strong-noise score illustrates that better probability estimates were attainable on these samples. It uses supervision unavailable at deployment.

## Reproducibility

We replayed from initialization with four CPU threads, seed 29, and the original minibatch order. The [epoch-two replay hashes](replay.json) match the archived weights, logits and all 1,080 score rows. We audited epoch-six selections, verified disjoint image IDs and reproduced the first 64 clean development logits by reloading the checkpoint. The [epoch-six directory](epoch-6/) contains the frozen logits, full score table, training history, summary and hashes (including weights and optimizer momentum). The recovery option saves training state atomically every 125 minibatches; rerun the same command with the same recovery path after interruption.

For training, use the command in the protocol with `--recovery-file results/longer29/last-step.pt`. To reproduce the primary comparison directly from the archived logits and scores, use the pinned repository requirements and the verified CIFAR-10 Python archive:

```sh
python -m studies.longer_training /path/to/cifar-10-python.tar.gz studies/resnet18/replication/epoch-2 studies/resnet18/longer-training/epoch-6 --output results/longer29/comparison.csv
```

The six-epoch result comes from one model initialization, one development split and two synthetic corruption families. No official test images or CIFAR-10-C outcomes were used. The five- and twenty-point thresholds were chosen after the earlier pilot. A next independent check should freeze the same primary criterion and training budget before running a different initialization.

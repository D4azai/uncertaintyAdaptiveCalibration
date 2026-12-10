# Replicating the confidence-selection failure

[Protocol recorded before outcomes](PROTOCOL.md) · [Matched comparisons at full precision](comparison.csv) · [One-page research note](../../../docs/notes/replication-typst.pdf)

The published seed-17 checkpoint and the new seed-29 checkpoint both chose the clean surrogate in 20/20 strong-blur contexts after one epoch. At epoch two of seed 29, all 20 contexts chose the moderate-noise surrogate (noise standard deviation 0.15). The conditional SAC-minus-pooled NLL difference under strong blur fell from +0.233 to +0.037 nats along that trajectory. Its epoch-two query-bootstrap interval was [+0.023, +0.051]. At strong noise the difference increased from +0.997 to +1.778, with an epoch-two interval of [+1.646, +1.914].

The surrogate library changed with the model. At epoch one of seed 29, clean calibration images had the lowest mean confidence in the noise library (0.569). At epoch two the moderate-noise surrogate had the lowest mean (0.626), while the strong-blur context pool averaged 0.567. In the reverse direction, strong-noise context confidence was 0.678 and clean calibration confidence was 0.672, despite clean and strong-noise query accuracies of 61.5% and 16.4%. A close match in this statistic can coexist with a large error-rate difference.

The two early checkpoints from seed 29 share an optimizer trajectory. All comparisons use the same 488 queries. Context counts and conditional intervals do not establish reliability across seeds, domains or converged classifiers. The sample-dependent failure warrants measuring the relationship between target summaries and labeled development temperatures before fitting a more expressive adaptive rule.

## Evidence and verification

The [epoch-one](epoch-1/) and [epoch-two](epoch-2/) directories each include all 1,080 scores, frozen logits, summaries, run metadata and SHA-256 hashes. The original checkpoint evidence is [one directory above](../). The independent audit reconstructed the temperatures and selection choices, checked the summary losses, and verified that input IDs matched the original pilot. Reloading each set of weights reproduced its first 64 clean development logits exactly on the same CPU host. Training times were 499.6 and 514.3 seconds for epochs one and two. Only the clean CIFAR-10 training archive supplied images and labels.

To regenerate the matched CSV from the repository root:

```bash
python -m studies.compare_checkpoints studies/resnet18 studies/resnet18/replication/epoch-1 studies/resnet18/replication/epoch-2 --output results/replication-comparison.csv
```

See the protocol for training and full score-audit commands. The [Quarto source](../../../docs/notes/replicating-the-blur-result.qmd) renders through Typst and XeLaTeX.

# Prior-art audit: adaptive calibrator ensemble on seed 29

Retrospective feasibility check on the archived six-epoch seed-29 model. This analysis is separate from the seed-43 replication. It asks whether a previously published continuous confidence-based rule also encounters difficulties under strong noise. It supplies no performance claim about other models or the authors' original benchmark.

## What the paper and public implementation specify

Zou, Deng and Zheng (ICCV 2023) train a calibrator on clean labeled examples and a second calibrator on a difficulty-reweighted sample of them. Equations 6–8 weight their calibrated logits using the ratio of mean target confidence to mean clean calibration confidence. Figure 8 already studies test-batch size, including 128 and comparisons with the full target set. Finite batches alone cannot support a novelty claim here. Their paper also explicitly discusses confidence being an unreliable measure of shift. [Primary paper, sections 3.4 and 4](https://openaccess.thecvf.com/content/ICCV2023/papers/Zou_Adaptive_Calibrator_Ensemble_Navigating_Test_Set_Difficulty_in_Out-of-Distribution_Scenarios_ICCV_2023_paper.pdf)

The released script calculates the weight directly, then mixes easy and hard calibrated logits; it also contains a separate probability-space variant. We evaluated only the equation-7 logit ensemble. The released code fits a divisor T, so mixing logits amounts to mixing **inverse temperatures**. The clean and hard fits in this study minimize NLL with T in [0.5, 3], using an independent bounded solver. We used the paper's CIFAR-specific hard ratio (nine errors per correct example), the public sampler's replacement policy and seed 333. The released generic ensemble script shows a correct-to-error ratio of 0.1. We explicitly used the CIFAR value of 1/9. This is a benchmark adaptation and an independent implementation. [Ensemble code](https://github.com/insysgroup/Adaptive-Calibrators-Ensemble/blob/218330eb842ea44495dce573c30250bb84ebce0a/run_ensemble.py#L96) · [Sampler](https://github.com/insysgroup/Adaptive-Calibrators-Ensemble/blob/218330eb842ea44495dce573c30250bb84ebce0a/utils.py#L19) · [Temperature fitting](https://github.com/insysgroup/Adaptive-Calibrators-Ensemble/blob/218330eb842ea44495dce573c30250bb84ebce0a/calibration_methods/temperature_scaling.py#L12)

## Evidence from the earlier developmental checkpoint

Unlabeled context and the 488 labeled scoring images are disjoint. The table averages over 20 draws of 128 context examples; query images are shared. ACE uses only labeled clean calibration examples. The original pooled-surrogate comparator additionally uses labeled surrogate corruptions, so its data budget differs. We compare ACE to a clean fit with identical temperature bounds.

| Condition | Mean weight on clean calibrator | Draws with weight > 1 | Clean TS NLL | ACE NLL |
| --- | ---: | ---: | ---: | ---: |
| Clean | 0.9971 | 6/20 | 0.6611 | 0.6613 |
| Noise 0.15 | 0.8547 | 0/20 | 2.8092 | 2.6822 |
| Noise 0.30 | 1.0295 | 20/20 | 4.4277 | 4.4841 |
| Blur 1 pixel | 0.8123 | 0/20 | 1.8970 | 1.8397 |
| Blur 2 pixels | 0.6863 | 0/20 | 2.5864 | 2.4312 |

The unmodified weighting rule can extrapolate: when target confidence exceeds clean calibration confidence, the difficult calibrator receives negative weight. On strong noise the resulting NLL was 0.0564 nats worse than clean TS. On moderate noise and both blur severities it improved on clean TS. This is evidence about the public logit-weighting rule under these development conditions. We did not tune or clip the weight.

To reproduce the [context rows](contexts.csv) and [temperature fits](fit.json), run from the repository root:

```sh
python -m studies.ace_feasibility /path/to/cifar-10-python.tar.gz studies/resnet18/longer-training/epoch-6 --output results/ace29
```

Validation checked the NLL minima independently in T-space, agreement between explicit logit mixtures and the effective inverse temperature, and identical fitted temperatures and all 100 weights after changing every development label.

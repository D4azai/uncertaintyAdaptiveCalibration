# Literature map and novelty audit

Initial targeted search, 10 December 2026. Coverage includes primary proceedings, journal abstracts and author preprints. This is a starting map for the full-text review.

| Work | Relevance to the design |
| --- | --- |
| [Guo et al., ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) | Single-temperature post-hoc scaling; reference for clean-validation TS. |
| [Ovadia et al., NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html) | Evaluates predictive uncertainty under shift; motivates distinguishing accuracy, probability quality and calibration. |
| [Hendrycks and Dietterich, ICLR 2019](https://danhendrycks.com/robustness/) | Common-corruption benchmark and official data sources. |
| [Nixon et al., 2019](https://arxiv.org/abs/1904.01685) | Calibration rankings depend on metric construction; retain binning sensitivity and proper scores. |
| [Mozafari et al., 2019 preprint](https://arxiv.org/abs/1911.11195) | Unsupervised temperature scaling already uses unlabeled shifted samples; a mandatory historical comparator. |
| [Park et al., AISTATS 2020](https://proceedings.mlr.press/v108/park20b.html) | Covariate-shift calibration through domain adaptation; document assumptions before comparing across settings. |
| [Tomani et al., CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Tomani_Post-Hoc_Uncertainty_Calibration_for_Domain_Drift_Scenarios_CVPR_2021_paper.pdf) | Domain-drift calibration with perturbed calibration data; match surrogate supervision across methods. |
| [Garg et al., 2022](https://arxiv.org/abs/2201.04234) | Predicting shifted accuracy from unlabeled data is related to estimating reliability but has a different estimand. |
| [Hu et al., ICML 2024](https://proceedings.mlr.press/v235/hu24i.html) | Pseudo-calibration under unsupervised domain adaptation; audit backbone and target-access differences. |
| [Roschewitz et al., 2025](https://arxiv.org/abs/2507.07780) | Natural-shift comparisons identify strong simple baselines and clean/shift trade-offs. |
| [Wang et al., Frontiers of Computer Science, online 2026](https://doi.org/10.1007/s11704-026-61118-3) | Uses unlabeled target data to anchor a labeled surrogate and estimate target temperature. Direct overlap with the broad premise. |
| [Zhang et al., ICML 2026](https://proceedings.mlr.press/v306/zhang26he.html) | Training-time target-agnostic method. Separate intervention class from post-hoc frozen-backbone comparisons. |

## Next review pass

Screen backward and forward citations from Wang, Tomani, Park and Roschewitz. Include multi-domain temperature scaling, TransCal, surrogate matching, label-shift calibration, sample-dependent temperature scaling, and methods for estimating calibration without target labels. Search by title and method in proceedings, OpenReview, arXiv and DOI records. Record exact queries, search date, versions, inclusion decisions and duplicates. For each close method extract target batch size, label access, calibration-set construction, tuning data, shift types, architecture access, compute, code/license and reported uncertainty. Check full texts and supplements before describing superiority or assigning priority.

Provisional opportunity: quantify incremental value and failure of adaptation at finite context sizes under family holdout, with equal surrogate information. If the audit finds an equivalent protocol, reproduce it first and revise the contribution before implementation. An interpretable negative result is admissible.

The [second-stage audit](MILESTONE_2.md) identifies the published SAC/STS pair as a direct antecedent and documents the resulting change in protocol.

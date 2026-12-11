# Comparator audit and feasibility study

## Decision

Adaptive surrogate selection and temperature regression have direct precedents. Benchmark SAC and pooled STS before building a learned alternative. The currently defensible objective is a matched evaluation of incremental benefit, harm and batch-size sensitivity across unseen shift families. Priority for this evaluation design remains unverified.

| Method and primary record | Information and adaptation | Implication |
| --- | --- | --- |
| [Salvador et al., sections 4 and 7.3](https://arxiv.org/pdf/2106.03762) | SAC fits a calibrator per labeled surrogate. Equations 5–7 select the surrogate closest to the unlabeled test set in mean top confidence. STS pools surrogates. Their recipe uses clean plus five pixelation levels. | Reproduce both rules. Hold the labeled library fixed. Their target-set summary and our disjoint context/query design are materially different deployment conditions. |
| [Yu et al., Algorithm 1 and section 4.3](https://proceedings.neurips.cc/paper_files/paper/2022/hash/b054fadf1ccd80b37d465f6082629934-Abstract-Conference.html) | Learns temperatures from multi-domain features and examines linear, ridge and nearest-neighbor regressors. | Regression to temperature has prior art. Record sample-level versus batch-level features and access to internal representations. |
| [Zou et al., ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Zou_Adaptive_Calibrator_Ensemble_Navigating_Test_Set_Difficulty_in_Out-of-Distribution_Scenarios_ICCV_2023_paper.pdf) | ACE combines calibrators for easy and hard data with a weight derived from the target set. | Compare adaptive weighting before attributing an advantage to shrinkage. |
| [Tomani et al., supplement, Algorithm 1](https://openaccess.thecvf.com/content/CVPR2021/supplemental/Tomani_Post-Hoc_Uncertainty_Calibration_CVPR_2021_supplemental.pdf) | Uses labeled validation perturbations to tune a calibrator. | Strong source-side control. [Public implementation](https://github.com/tochris/calibration-domain-drift). |
| [Penso and Goldberger](https://arxiv.org/abs/2409.04241) | Adjusts source accuracy estimates for target calibration in the context of domain adaptation. | Record access to the adapted classifier before making matched comparisons. [Public implementation](https://github.com/cobypenso/unsupervised-target-domain-calibration). |
| [Wang et al., publisher record](https://doi.org/10.1007/s11704-026-61118-3) | Uses target data to anchor construction of a labeled surrogate. | High-priority comparator. Publisher abstract verified; precise construction, reference implementation and tuning budget remain to verify. |

Searched paper titles and combinations of “surrogate calibration set”, “unlabeled target temperature”, “multi-domain temperature scaling regression”, “target batch size” and author/code names on 10 December 2026. This pass inspected the SAC equations, ACE paper and supplement, MD-TS regression ablations, Tomani supplement and UTDC algorithm. Public code discovery does not establish permission to redistribute. Neither Tomani nor UTDC returned a root file named LICENSE in the GitHub lookup. License status remains unverified; this study independently implements the SAC selection rule.

## Digits development run

From the repository root with the existing pinned requirements, run `python -m studies.sac_feasibility > results.csv`. Compare with [the committed per-run CSV](../studies/sac_digits.csv). Two executions here produced identical CSV bytes. Code checks that train, calibration, context and query IDs are disjoint within each seed. The frozen MLP, NLL temperature optimizer and scoring functions come from the existing pilot. The study uses seeds 17, 29 and 43, six Gaussian-noise calibration sets including clean, and Gaussian blur on disjoint development images. Each seed has 128 context candidates and 232 query images. Contexts of 16, 32 and 128 are nested. Each seed supplies one context per size, so cross-context uncertainty is unresolved. The temperature bounds are the pilot's exp(±4); the confirmatory protocol specifies tighter bounds.

| Blur sigma | Clean TS | Pooled surrogate TS | SAC |
| ---: | ---: | ---: | ---: |
| 0 | 0.1231 | 0.1610 | 0.1212 |
| 0.6 | 0.2040 | 0.3182 | 0.1995 |
| 1.0 | 0.9256 | 0.8979 | 1.1425 |

Values are mean query NLL in nats over seeds with context size 128. Lower is better. At the strongest blur, SAC selected the highest-noise surrogate in all three runs. The observed boundary selections motivate logging the selected level and distance to each surrogate. They do not establish the cause of the loss. These numbers exercise the published selector with a different model, image set, corruption and context policy. They cannot verify the authors’ reported benchmark scores.

## CIFAR feasibility and outstanding gates

| Artifact | Provenance and budget |
| --- | --- |
| CIFAR-10 Python archive | Expected MD5 c58f30108f718f92721af3b95e74349a from the [torchvision loader](https://github.com/pytorch/vision/blob/main/torchvision/datasets/cifar.py). |
| CIFAR-10-C v1 | Expected MD5 56bf5dcef84df0e2308c6dcbcbbd8499, archive 2.9 GB. Five contiguous severity blocks preserve original image indexing. [Official record](https://zenodo.org/records/2535967). |
| Storage and compute | About 19 GiB free locally at inspection; budget at least 6 GB for the corruption archive plus extraction. Cache logits once per checkpoint. Forty test conditions × 10,000 images × ten float32 logits require 160 MB per seed before metadata. PyTorch was absent and no NVIDIA CLI was found; GPU training throughput remains unmeasured. |
| Split manifest | Use original CIFAR batch order for IDs. Stratify the training split once with split seed 17, fixed across model seeds. Assign 4,000/500/500 IDs per class to training/calibration/development. Permute test IDs independently with NumPy PCG64 seed 17; first 2,000 are context, remainder are query. Archive and hash actual ID arrays against verified input archives before any CIFAR training. |

No CIFAR data, checkpoint or confirmatory label was used for this development run. Expected hashes above are upstream values. Remaining gates are local archive verification, materialized split manifests, measured training time, Wang method extraction, and a CIFAR development-only baseline run. Do not use these Digits results to tune against held-out CIFAR families.

## CIFAR-10 development update

The archive, materialized split IDs, and one-seed CPU development comparison have now been verified. See the [development run record](../studies/cifar10/README.md). ResNet training and the detailed Wang comparator audit remain open.

The [one-epoch ResNet-18 development study](../studies/resnet18/README.md) now measures CPU training cost and tests both transfer directions. The three-seed confirmatory benchmark remains pending.

## Six-epoch initialization replication

The [prespecified seed-43 comparison](../studies/resnet18/seed43/README.md) used the seed-29 data and minibatch order. Seed 43 missed the confidence criterion (−8.9 percentage points) despite a 62.7-point accuracy drop. On strong noise SAC incurred 0.375 additional NLL nats relative to pooled scaling, compared with 1.379 for seed 29. Strong blur yielded a smaller contrast in the opposite direction. These two initializations identify sensitivity worth testing on held-out shifts. They cannot estimate performance across domains.

The [ACE feasibility audit](../studies/resnet18/ace-audit/README.md) documents prior work on finite target batches and a separate retrospective experiment on seed 29. The Wang comparator audit and confirmatory benchmark remain open.

## Advancement decision

The [decision record](M2_DECISION.md) documents the comparative-study pivot, evidence for the roadmap gate, and the unavailable Wang manuscript. The [engineering benchmark](../benchmark/README.md) implements the next milestone.

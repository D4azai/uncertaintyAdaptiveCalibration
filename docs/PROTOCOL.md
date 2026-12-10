# Scientific protocol v0.1

## Scope and access

We study predictive class probabilities of a frozen closed-set classifier under appearance shift. The unknown quantity is the target conditional class distribution. Entropy is an observable summary of predictions. It does not identify separate epistemic and aleatoric components. Corrupting an image can change its informativeness, so the protocol does not assume an invariant conditional label law.

Let Z=f(X) be K logits, D the deployment environment, B an unlabeled context of m examples drawn from D, and (X,Y) a disjoint query from the same environment. A rule maps B to inverse temperature b in [0.05,20]. It issues probabilities q_b(k|x)=softmax(b f(x))_k. The positive scalar preserves each query's predicted class. Deployment receives neither query labels, corruption identifiers, severity, nor future batches. Fit a separate calibrator for each classifier using only the allowed development data.

## Objective and identification

Define R_D(b)=E_D[log sum_j exp(b Z_j) − b Z_Y]. The derivative is E_D[sum_j q_b(j|X) Z_j − Z_Y]. The second derivative is E_D[Var_{j~q_b}(Z_j)], which is nonnegative for finite logits with finite second moments. Thus a labeled oracle can minimize this one-dimensional convex objective. The first derivative includes an unobservable target-label term.

For example, let every binary prediction have logits (1,0). Two domains with class-1 probabilities 0.6 and 0.9 (class 1 denotes the first logit) generate identical unlabeled logits. Their optimal inverse temperatures are log(0.6/0.4) and log(0.9/0.1). Even infinite unlabeled batches cannot distinguish them. Any transfer therefore depends on a relationship learned from development environments. Our experiment tests that relationship. It supplies no distribution-free guarantee.

For an adaptive rule g, evaluate E_B R_D(g(B)). Primary estimand: mean paired NLL difference, adaptive minus pooled surrogate TS, equally weighted over prespecified families, then severities within family and model seeds. Negative favors adaptation. Top-label calibration separately asks whether P(correct | top confidence=c)=c. NLL also reflects the quality of the entire predictive distribution.

## Questions and provisional hypotheses

1. Does unlabeled context yield incremental predictive value beyond training on the same labeled surrogate environments? H1: primary mean difference < 0 at m=128. A positive interval contradicts H1; an interval spanning zero is inconclusive.
2. Does finite context size make adaptation harmful? Compare m=16, 32, 128 and 512, paired within condition. Estimate harm frequency and worst-family loss alongside averages. Test whether shrinkage reduces loss relative to the same unshrunk rule at m=16. Treat this as secondary.
3. Do summary collisions explain failure? On development domains, identify similar summaries with markedly different labeled oracle temperatures. Freeze similarity and discrepancy thresholds before inspecting test labels. Include the identical-logit example as a controlled negative control. Treat natural-shift transfer and mixed environments as exploratory.

## Candidate method and comparators

Start with normalized mean predictive entropy and mean top-two probability margin of unscaled outputs. Fit a regularized linear map from these two context summaries to log inverse temperature, clipped to the declared bounds. Fit by query NLL on disjoint labeled development queries from the same environment. Compare against an intercept-only model and temperature fitted to pooled labeled development queries. Cross-validate by holding out an entire development family. A secondary shrinkage rule interpolates log inverse temperature toward the pooled estimate with weight m/(m+k); select k only on development. The candidate is a falsifiable starting point, with originality pending full-text comparison.

| Comparator | Information available | Purpose |
| --- | --- | --- |
| Raw softmax and clean TS | Frozen model; clean validation labels for TS | Cost and accuracy controls |
| Pooled surrogate TS | Same labeled surrogate budget as candidate, family-balanced | Primary comparator isolating the value of target context |
| Nearest surrogate temperature | Same surrogate library and unlabeled context | Tests whether a regression improves on simple matching |
| Published UTS and Wang et al. target-anchored method | Unlabeled target context; source and model access as their protocols require | Audit implementation details, match context and report unequal inputs or compute separately |
| Labeled target TS | Independent labeled target context | Diagnostic with privileged information; finite-sample fit can underperform |

## Data and evaluation

Primary: CIFAR-10 and official CIFAR-10-C, ResNet-18 with CIFAR-sized stem, three training seeds (17, 29, 43). Stratify the original training images into 40k classifier-training, 5k calibrator-fitting, and 5k development-selection images. Generate surrogate corruptions only from the latter two splits, keeping original image identities disjoint across roles. Train the classifier solely on its training split. Do not import checkpoints trained on the calibration split.

Development families: noise and blur. Use Gaussian, shot and impulse noise, plus defocus, glass, motion and zoom blur. For method selection alternate the two family holdouts, reporting each direction. Primary test: the weather and digital benchmark groups, with snow, frost, fog, brightness, contrast, elastic transform, pixelation and JPEG compression, each at official severities 1–5. The clean test is a separate diagnostic. Preserve this intentionally narrow family generalization claim; two held-out families cannot quantify variability across all possible shifts.

Use one seeded permutation of official test image IDs across all corruptions and severities. Reserve 2,000 IDs for context and 8,000 for scoring. Draw 20 reproducible context subsets per size from the context pool; allow overlap across repeats, use nested sizes and the same selections for all methods. Score on disjoint query IDs. The oracle fits on context labels only in a separate diagnostic job. Disable query-driven updates. Replicate on CIFAR-100-C, then test another architecture and natural shift separately. Confirm data/model provenance and compute feasibility in milestone 2.

Primary endpoint is NLL in nats. Also report multiclass Brier (summed over classes), 15-bin equal-width top-label ECE, equal-mass bin sensitivity, reliability plots with counts, accuracy, clean NLL change, and time per context. Report per-seed paired differences. For a conditional 95% interval on the benchmark, bootstrap original query IDs jointly across corruptions, severities and methods while holding trained checkpoints and sampled contexts fixed. Separately show context variability and seed range; the conditional interval excludes both sources of uncertainty. Avoid treating repeated versions of an image or overlapping contexts as independent evidence. Report the baseline comparison even if every adaptive variant loses. A strong method claim requires improvement over the closest applicable published baseline and replication.

## Amendment following the prior-art audit

The nearest-surrogate comparator now explicitly includes Salvador et al.'s published mean-maximum-probability SAC selector and the corresponding pooled STS control. Keep both on the same surrogate library, with identical labeling, model and compute accounting. Report the originally specified pooled comparator as primary and SAC as a prespecified paired secondary contrast. Preserve a disjoint query set for each method. Pixelation belongs to the primary test family, so use a development corruption for the matched comparison and disclose that substitution. Report any reproduction using the authors' pixelation recipe separately and exclude overlapping test corruptions from that comparison. See the [audit and development run](MILESTONE_2.md).

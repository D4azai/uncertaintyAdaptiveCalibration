# Research roadmap

Working protocol v0.1, 10 December 2026. This commit records the design before new experiments. It is a versioned internal plan. The Digits pilot predates it.

| Milestone | Deliverable | Decision before advancing |
| --- | --- | --- |
| 1. Formulation | This roadmap, literature map, mathematical problem and candidate benchmark | State precisely which data each method can use and which result would contradict the hypothesis. |
| 2. Prior art and feasibility | Full-text evidence matrix, citation chaining, implementation and license audit, hardware budget, dataset checksums and split manifest | Reproduce source TS and one close adaptive comparator on development data. If the candidate duplicates prior art, pivot to a comparative study of failure conditions. |
| 3. Benchmark engineering | Modular loaders, frozen logits, metrics, deterministic splits, CPU smoke test and CI | Reconcile NLL, Brier and ECE against independent calculations. Verify sample-ID disjointness, positive-temperature rank invariance and scorer-only access to target labels. |
| 4. Development | Fit the adaptive rule on labeled development environments, ablate its components and audit failure cases | Use held-out development families to lock features, regularization, batch policy, reference implementation, and numerical tolerances. Record any changes to v0.1 with rationale. |
| 5. Confirmatory evaluation | Tag protocol and code, freeze manifests and execute all comparisons once | Report every prespecified condition, seed, compute cost and failure. Post-freeze changes create exploratory analyses with a new version. |
| 6. External validity | Repeat on CIFAR-100-C and a different architecture, then on a natural shift if compatible data and compute are available | Bound conclusions to tested settings. Record discrepancies and missing replications. |
| 7. Manuscript and release | LaTeX manuscript, bibliography, generated tables and figures, reproducibility appendix, artifact manifest and release tag | An independent clean-environment run reproduces the primary table. Trace every numeric claim to an artifact and every literature claim to a primary source. Decide submission scope from the evidence. |

## Repository ownership by directory

The pilot keeps its existing root entry point. This milestone establishes docs/ and paper/. Add executable modules with their first working implementations.

| Planned path | Responsibility |
| --- | --- |
| src/uqcal/data/ | Source partitions, domain transforms, image IDs and unlabeled context batches |
| src/uqcal/models/ | Train classifiers, verify checkpoints, export frozen logits |
| src/uqcal/calibration/ | Fit source/surrogate calibrators and adapt from unlabeled context |
| src/uqcal/evaluation/ | Isolated label-aware scoring, paired contrasts and uncertainty intervals |
| configs/ and manifests/ | Seeds, split IDs, checksums, hardware, package lock and commands |
| tests/ | Numerical reference cases, leakage and reproducibility checks |
| artifacts/ | Generated outputs keyed by commit, config and input hashes. Publish large files separately under compatible licenses. |
| paper/ | Evidence ledger now, LaTeX source and generated figures after the result pipeline is stable |

Every run records the commit, environment, checkpoint hash, seed, split hash, corruption configuration and per-image predictions or sufficient statistics with IDs. Keep downloaded images and restricted checkpoints outside Git. Log failed runs. A result table must regenerate from archived inputs with one documented command.

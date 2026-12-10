# Early-checkpoint replication protocol

The first one-epoch ResNet selected the clean temperature for strong blur in all 20 context draws. This development study asks whether the observation survives a change of initialization and a second epoch of training. Read each comparison separately:

- Initialization: published seed 17 at epoch 1 versus seed 29 at epoch 1.
- Training stage: seed 29 at epochs 1 and 2 along the same SGD trajectory, retaining momentum.

The architecture, 40,000 training IDs, minibatch order (seed 17), optimizer, all evaluation IDs, training and evaluation precision, surrogate library, noise fields, and 20 context draws remain fixed. Evaluate the model in inference mode between epochs. BatchNorm running statistics are updated only on training minibatches. Preserve the original one-epoch run. Record all six conditions at both new checkpoints, with all three context sizes and methods.

Primary descriptive readout: in noise-to-strong-blur transfer at context size 128, count how often SAC chooses the clean surrogate out of 20 draws. Report the strong-blur context mean confidence, clean calibration mean confidence, clean/blur query accuracy and paired SAC-minus-pooled NLL. Repeat for strong noise as a secondary readout. Positive NLL differences favor pooling. Keep the existing conditional query bootstrap and present unrounded data. The contexts reuse the same pool; counts summarize the realized selections and do not measure frequency across independent domains.

This design changes one model initialization. Two checkpoints from seed 29 are correlated. A longer run may improve or degrade calibration, and two epochs are insufficient to assess converged models. No held-out corruption family or official test label enters this study. Determine whether the failure survives across these checkpoints before proposing new batch statistics.

## Reproduce

From the repository root, with the same CPU PyTorch 2.6.0 build as the original pilot:

```bash
python -m studies.resnet_development /path/to/cifar-10-python.tar.gz --init-seed 29 --epochs 2 --each-epoch --output results/replication29
python -m studies.summarize_resnet /path/to/cifar-10-python.tar.gz results/replication29/epoch-1
python -m studies.summarize_resnet /path/to/cifar-10-python.tar.gz results/replication29/epoch-2
```

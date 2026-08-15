# Anchor Dose and Structured Shuffle Ablation V1

Two from-scratch 5000-step runs reuse the exact completed Dense Anchor1 protocol.

- Anchor-Strong uses the correct detached Expected correspondence and exactly 2x the stored Anchor1 lambda.
- Anchor-Shuffle uses exactly the stored Anchor1 lambda, but circularly shifts the descriptor target field and candidate-valid mask by one quarter of native height and width.

Both rerun the original deterministic 32-batch calibration as an audit, compare it with the stored Anchor1 calibration, reset model/seed/DataLoader/Adam, and then begin formal training from step 1. Validation is fixed at 1250/2500/3750/5000. Patient4 remains locked.

The shuffle preserves descriptor vector values, magnitude distribution, and local field structure except at the circular seam. It changes anatomy-to-correspondence alignment without using any organ mask.

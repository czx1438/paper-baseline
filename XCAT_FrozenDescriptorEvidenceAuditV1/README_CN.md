# Frozen Descriptor Evidence Audit V1

本轮只运行 Frozen Descriptor Evidence Audit，不训练 reliability head，也不训练 registration。

正式测试固定使用未在历史 descriptor audit 中出现的 synthetic geometry IDs `513..683`，共171个case，覆盖19 slices x 9 phases；每个case按ID轮换severity 0/1/2/3。IDs `171..341`和`342..512`分别预留给未来 reliability-train/val，本轮不读取。

每个scale0 correspondence点的标签是 Expected descriptor 与synthetic GT DVF之间的native-pixel EPE。GT只用于标签。审计域由Fixed PET自身的5%低计数阈值前景与descriptor candidate-valid共同确定，不使用Heart/Liver mask。

第一版证据：finest entropy、pmax、margin；Scale2/1/0 disagreement；四种不改变几何的PET扰动稳定性；final与Scale2搜索边缘风险。

输出：

- `frozen_descriptor_evidence_summary.json`
- `heldout_geometry_case_summary.csv`
- `heldout_descriptor_evidence_points.npz`

Summary报告Good/Bad AUROC、AUPRC、严格等量risk quintiles、large-deformation Q4和三组互补性四象限。只有augmentation/cross-scale在held-out上稳定补充entropy，才进入tiny reliability head；本轮禁止registration训练。

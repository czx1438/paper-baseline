# Anchor Dose/Shuffle Good-Mid-Bad Audit V1

在 patient2 的固定 171 对上，对同步 checkpoint 比较。runner 可通过 `STEP` 选择步数（默认2500；正式最终结果使用5000）：

- Original：无 correspondence Anchor；
- V2：Scale2->Scale1->Scale0，无 EPE Anchor；
- Anchor1：正确 Expected correspondence 的原始 EPE 权重；
- Strong：正确 Expected correspondence，权重严格为 Anchor1 的 2 倍；
- Shuffle：Anchor1 权重，但 target field 与 valid mask 做固定四分之一图像 circular shift。

GT Heart boundary 只用于定义 Good `<2 px`、Mid `2-8 px`、Bad `>8 px` 并判卷，不进入 descriptor 或 registration inference。主输出为 `anchor_dose_shuffle_good_mid_bad_table.csv`，完整结果为 `retention_summary.json`。

启动前会检查五个 checkpoint 均为 step2500，锁定训练协议、descriptor/LDM SHA、统一方法的 shared-step0 SHA，以及 Original 与统一模型 step0 的逐 tensor state hash。Strong/Shuffle 的 mode 和 multiplier 也会硬检查。

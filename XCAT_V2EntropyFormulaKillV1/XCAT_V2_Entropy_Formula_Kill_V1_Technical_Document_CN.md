# XCAT V2 Entropy Formula Kill V1

## 1. 研究问题

本实验不再测试 entropy 是否能预测 correspondence 错误。已有分类审计已经表明 entropy 有效。这里仅测试 Anchor2 失败是否来自加权公式。

两条从零训练分支均使用 V2 Swin-context correspondence 架构、Dense Anchor1 的 Expected-offset target，以及同一套基础 registration loss。

## 2. Hard Release

在固定 32 个无更新校准 batch 上汇总 foreground、candidate-valid、endpoint-valid 点的 descriptor entropy，并冻结全局 80% 分位阈值 T。训练期间：

L_anchor = mean(EPE(u, d_corr) | H < T)

H >= T 的点完全不产生 Anchor 梯度。阈值不使用 Heart 或 Liver mask，也不按每个 pair 重新计算。

若某个 pair 没有保留点，该 pair 的 Anchor loss 为可反向传播的 0，不产生 NaN。

## 3. Absolute Weighting

先在同一批校准点冻结：

r_bar = mean(exp(-H))

训练期间：

L_anchor = mean(exp(-H) * EPE(u, d_corr)) / r_bar

分母不是当前 pair 的 sum(exp(-H))。因此一张图整体 entropy 高时，其 Anchor 梯度确实减弱；除以全局 r_bar 仅用于让整体量级与 Anchor1 可比较。

## 4. Anchor lambda 校准

两个模式分别在完全相同的 32 个确定性 batch 上测量 active Anchor loss，并冻结：

lambda = median(0.1 * abs(L_old) / L_anchor)

校准后重新载入共享 step0、重新设置 seed、重建 DataLoader 和 Adam，再从 step 1 开始正式训练。校准不会消耗正式训练的数据顺序。

## 5. 公平性合同

- 新分支继续使用文件 SHA256 为 `6390afb8b837f998e728c6e1f3dbbe6838f8b259e01e235ff33a594f4271edeb` 的 V2 step0。
- Original 与 V2 的 checkpoint 文件 SHA 可以因 metadata 不同而不同；公平性检查比较双方 `model_state_dict` 的逐 tensor bit-exact hash。
- model seed = 20260808；data seed = 20260809。
- graph = bidirectional_reference；每步 4 条有向边。
- lr = 1e-4；smooth = 0.4；inverse = 0.002。
- 5000 steps；在 1250/2500/3750/5000 同步验证；checkpoint 每 500 steps。
- patient 4 始终锁定；训练和阈值校准不读取 Heart/Liver mask。
- Original 与 V2 的结构差异、Anchor1/Anchor2/新分支的 Anchor loss 差异是实验变量，不应被描述为网络和 loss 完全相同。

训练启动时必须读取历史 Original protocol，并检查共享 step0 SHA 和所有可用协议字段。最终统计还应逐 pair 检查 `heart_dice_before` 与 large-motion threshold 一致。

训练启动前还必须读取历史 Anchor1 与 Anchor2 protocol，检查二者使用同一 V2 step0 文件、相同 seed、graph 与基础 loss 参数。两条新训练都成功结束后，双卡脚本自动对 Original、Anchor1、Anchor2、Hard Release、Absolute Weighting 五组再次运行公平性 verifier。

## 6. 日志

训练和验证同时记录：普通 Anchor EPE、Anchor2 的 pair-normalized EPE、fixed-denominator EPE、全局校准 absolute EPE、Hard Release EPE、Hard retained/released fraction、entropy 分位数和 reliability mean。

主比较仍是同步 step 的 Heart Dice/ASSD，large-motion subgroup 优先。机制解释同时看普通 `anchor_epe_px`，不能把不同公式的 active loss 当成可直接横比的 EPE。

## 7. 训练后机制验收

5000 steps 后必须在完全相同的 patient-2、171 pairs 上重新运行 Good/Bad Correspondence Retention Audit，并同时比较：

- V2 without Anchor；
- Dense Anchor1；
- Entropy Anchor2；
- Hard Release；
- Absolute Weighting。

冻结定义：descriptor boundary error `<2 px` 为 Good，`>8 px` 为 Bad。报告 Good preservation、Bad correction、overall/large-motion Heart Dice。Hard Release 的预期是相对 Anchor2 提高 Bad correction 且不显著破坏 Good preservation；Absolute Weighting 的重点是困难 pair 与 large-motion 的 Bad correction。若 Dice 小幅变化但 retention 机制未按预期改变，不应宣称公式假设得到支持。

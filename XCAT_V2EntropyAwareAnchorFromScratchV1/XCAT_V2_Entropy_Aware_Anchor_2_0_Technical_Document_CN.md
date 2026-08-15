# XCAT V2 Entropy-aware Anchor 2.0 技术说明

## 1. 实验问题

Anchor 1.0 对所有有效前景位置等权约束最终 DVF 接近冻结 descriptor correspondence。Audit2 已显示，高 entropy correspondence 更容易出现严重边界错误。因此 Anchor 2.0 只检验一个变量：对低不确定性 correspondence 施加更强约束，是否比统一信任全部 correspondence 更有利于真实解剖配准。

## 2. 唯一方法变化

冻结的 Scale0 3x3 correspondence posterior 为 `p_i(x)`：

```text
H(x) = -sum_i p_i(x) log p_i(x)
r(x) = exp(-H(x)) = 1 / effective_candidate_count(x)
e(x) = ||u_pred_px(x) - d_corr_px(x)||_2
L_anchor2 = sum_x valid(x) r(x) e(x) / sum_x valid(x) r(x)
```

`d_corr`、posterior、entropy 和 reliability 全部 detach。梯度只更新 registration network。目标仍为 expected offset，不改成 MAP；预测 DVF 与目标均转换为 native-pixel `[dy, dx]` 后计算 EPE。

## 3. 不变项与公平性

- 与 Anchor 1.0 使用同一个 V2 shared random step0 checkpoint。
- 相同 model seed、data seed、训练 patient、每步 slice、四条有向边及增强顺序。
- 相同 V2 architecture、PET-LDM、continued-control descriptor、Scale2-to-Scale1-to-Scale0 correspondence、decoder 和 SVF。
- 相同 image、latent、smooth=0.4、inverse loss 和 Adam 学习率。
- 相同 500-step warmup，验证步为 1250/2500/3750/5000，checkpoint 每 500 步保存。
- Anchor2 使用相同的 32 个确定性 calibration batches，但根据加权 Anchor EPE 独立校准 lambda，使初始 Anchor 项约占旧 loss 的 10%。不能复用 Anchor1 的 lambda。

## 4. 训练与验证输出

除原有 Heart/Liver Dice、ASSD、HD95、centroid、NCC/MSE、inverse RMS、neg ratio、folds、min Jacobian 和 OOB 外，新增：

- `anchor_epe_px`: 普通 unweighted EPE，与 Anchor1.0 同名同义。
- `anchor_epe_entropy_weighted_px`: Anchor2.0 实际优化的 entropy-weighted EPE。
- `descriptor_entropy_mean` 与 q20/q50/q80/q90。
- `descriptor_reliability_mean`。
- `low_entropy_anchor_epe_px` 与 `high_entropy_anchor_epe_px`: 按 entropy 精确排序后的最低/最高 20% EPE。
- 所有数值字段自动生成 `large_motion_*` 版本。

## 5. 第一阶段判据

先比较 Anchor2@1250 与 Anchor1@1250，重点依次为 large-motion Heart Dice/ASSD、overall Heart Dice/ASSD、HD95 和 topology。必须同步数比较，不能拿不同步数或 best checkpoint 直接做因果结论。

若 weighted EPE 明显下降而 anatomy 不改善，说明选择性 correspondence-to-DVF coupling 不是主要瓶颈；若 anatomy 改善且 topology 不退化，再继续到 5000 步并做 logical-slice clustered paired inference。

## 6. 核心文件

- `train_xcat_cc_lwca_v1.py`: Anchor2 loss、校准、训练、验证和 checkpoint。
- `smoke_test_xcat_v2_entropy_anchor_v1.py`: native-pixel 单位、detach、梯度、uniform/peaked posterior 和选择性加权测试。
- `run_xcat_v2_entropy_anchor_from_scratch_v1.sh`: 服务器预检及正式训练入口。

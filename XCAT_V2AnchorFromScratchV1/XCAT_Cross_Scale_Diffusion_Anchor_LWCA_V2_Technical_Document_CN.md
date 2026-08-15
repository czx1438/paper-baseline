# XCAT Cross-Scale Diffusion Anchor CC-LWCA V2 技术文档

## 1. 实验问题

V1/V1.1 使用 `Scale1(r=4) -> Scale0(r=1)`。冻结 correspondence 审计显示，large-motion/high-noise 条件下，`Scale2 -> Scale1(r=1)` 相比 Scale1 expected center 将 EPE 从约 5.66 px 降至约 3.63 px，cluster bootstrap 方向一致；加入 Scale3 没有额外收益，reciprocal 重排反而退化。因此 V2 只验证一个机制：更稳定的 Scale2 diffusion anchor 能否转化为最终 Heart Dice/ASSD 收益。

## 2. 唯一结构变化

V2 correspondence 链固定为：

```text
Scale2 adapted-LDM native Cost, radius=3
                  |
        expected offset c2
                  |
显式 dy/dx 单位换算到 Scale1
                  |
Scale1 centered residual Cost, radius=1
                  |
        refined offset c1
                  |
显式 dy/dx 单位换算到 Scale0
                  |
Scale0 centered residual Cost, radius=1
                  |
9-candidate posterior + final center
                  |
原 CC-LWCA 动态 Moving raw-LDM K/V
```

跨尺度位移由 `resize_feature_offset()` 转换。它不仅调整空间尺寸，还分别按目标/源网格的 `(H-1)`、`(W-1)` 比例缩放 `dy/dx`，所以三个尺度的 offset 始终以各自 feature-grid pixel 表示。

## 3. 保持不变的部分

- PET-LDM、continued-control Geometry Adapter 冻结。
- raw LDM tap 的 Moving/Fixed 方向和 score packing 不变。
- Query 架构不变。`QUERY_MODE=swin_context` 对应 V1.1；`fixed_query` 对应 V1。
- Scale0 Moving raw-LDM K/V 的动态采样、3x3 posterior bias、fusion 不变。
- `lwca2/3/4`、decoder、RegistrationHead、SVF integration 不变。
- image/latent/smooth/inverse loss、四边采样、验证集、初始化与训练预算不变。
- 不使用 Scale3、reciprocal re-ranking、Image descriptor 或新增 reliability gate。

因此，与选中的 V1/V1.1 Query 对照相比，V2 的可归因变量只有 coarse anchor 路径。

## 4. Query 选择

V2 同时实现两个入口，但正式主实验只能预先选择一个：

- `v2_fixed_query_r1`：复用 V1 的 Fixed raw-LDM Query。
- `v2_swin_context_r1`：复用 V1.1 的 Fixed raw-LDM + pair-Swin Query。

应根据 V1 与 V1.1 固定 5000-step 结果预先选择更好的 Query，然后冻结。禁止看完 V2 结果后再挑 Query。

`summarize_xcat_cc_lwca_v1.py` 不再硬编码主方法，必须显式传入 `--primary_method v2_fixed_query_r1` 或 `v2_swin_context_r1`。

## 5. 模型内部路径

Scale2/Scale1 只决定 Scale0 在哪里搜索。最终 CC-LWCA 仍执行：

```text
Fixed raw LDM -> Q
Moving raw LDM at x+c1+delta -> K,V
Scale0 r1 descriptor posterior -> geometry logit bias
Q/K/V attention -> M_corr
pair-Swin + M_corr -> global skip
Fixed raw LDM + M_corr -> latent skip
original decoder -> SVF
```

Moving raw LDM 不能绕过 correspondence 直接进入 finest latent skip。

## 6. 强制审计

训练前 smoke/preflight 强制检查：

1. 合成位移在 Scale2 `(1,-1)`、Scale1 `(2,-2)`、Scale0 `(4,-4)` 的三级链最终恢复 `(4,-4)`。
2. 实际协议字段必须为 anchor scale/radius `2/3`、refine `1/1`、fine `0/1`。
3. raw taps 可逐位重建旧 score1，Moving/Fixed 方向不靠通道猜测。
4. Original 必须调用旧 lwca1；V2 必须 `old_lwca_called=0`。
5. Q/K/V、fusion 梯度 finite 且非零；pair-LDM c1 bypass 梯度为零。
6. R1 candidate count 必须为 9，并报告有效候选比例。
7. 所有方法严格加载同一个共享 step-0 state。
8. V2 step-0 必须与实际 selected V1/V1.1 的共享 step-0 checkpoint 逐 tensor `torch.equal`；不相等立即停止。
9. descriptor provenance 必须与 fixed-step audit 的 continued-control state 一致。
10. patient 4 不得进入 preflight 或训练。

## 7. 新增日志

训练与验证记录：

- `anchor_scale/radius`, `refine_scale/radius`, `fine_scale/radius`
- `anchor_entropy`, `refine_entropy`, `fine_entropy`
- Scale2 anchor magnitude
- Scale1 transported-center、residual 与 refined-offset magnitude
- Scale0 center/residual magnitude
- attention semantic/geometry logit std、entropy、valid candidate statistics
- Heart/Liver Dice、ASSD、HD95、centroid、NCC/MSE
- large-motion subgroup、Jacobian、negative ratio、folds、inverse RMS、OOB

## 8. 决策标准

主比较必须是同一 Query、同一步数的 `V2 - V1/V1.1`：

- Primary subgroup：large-motion Heart。
- Primary endpoints：Heart Dice 与 Heart ASSD。
- Secondary：overall Heart、HD95、centroid、NCC/MSE、Liver 与 foreground。
- Safety：negative Jacobian/folds 不增加，minJac/OOB/inverse 不出现实质退化。
- 统计：以 logical slice 为 cluster 做 paired bootstrap，报告均值差、95% CI 和 positive-cluster fraction。

正式 old-anchor 因果对照不要求重复训练。`compare_v2_to_selected_v1.py` 直接读取同一步数的 V2 与 selected V1/V1.1 validation JSON，并强制检查：

- `(patient, slice, phase)` 键逐项一致；
- `heart/liver/foreground` 未配准基线逐项一致；
- large-motion Q4 threshold 一致；
- Dice 采用 `V2-V1`，ASSD/HD95/centroid 采用 `V1-V2` 的正向收益定义；
- logical slice clustered paired bootstrap；
- negative Jacobian tolerance 固定为 `1e-6`，同时报告 folds、minJac、inverse RMS 和 OOB。

正式验证节奏固定为 `1250/2500/3750/5000`，与正在运行的 V1/V1.1 一致。

若 V2 提升且拓扑安全，支持“cross-scale diffusion anchor 改善大运动搜索”；若 correspondence 审计改善但 registration 不改善，则说明瓶颈位于 correspondence-to-deformation transfer，而不能继续堆更多尺度。

## 9. 核心文件

- `xcat_cc_lwca_common_v1.py`：三级 diffusion Cost、单位换算、payload 与审计。
- `TransModels/XCATCorrespondenceConditionedLWCAV1.py`：保持不变的 Query、动态 K/V、attention 与 fusion。
- `train_xcat_cc_lwca_v1.py`：训练、完整解剖/相似性/拓扑验证与新增三级日志。
- `smoke_test_xcat_cc_lwca_v1.py`：三级已知位移、方向、候选和梯度测试。
- `preflight_xcat_cc_lwca_v1.py`：真实模型、权重来源、bit-exact 初始化与网络路径检查。
- `compare_v2_to_selected_v1.py`：V2 与已训练 old-anchor 对照的逐 pair 配对统计。
- `run_xcat_cross_scale_anchor_lwca_v2.sh`：单方法优先运行入口。

# Real-XCAT Descriptor to Registration Anatomy Transition Audit V1.1

本诊断只使用 patient2 的真实 Fixed/Moving Heart masks 作为 privileged judge，不声称存在真实 point-to-point DVF。

## 固定定义

对 descriptor-supported Fixed Heart boundary point：

- `D+`：Expected descriptor endpoint 到 Moving Heart boundary 的距离 `<2 px`，称为 anatomy-compatible。
- `D-`：距离 `>=2 px`，称为 anatomy-incompatible。
- `R+ / R-`：registration endpoint 使用同一定义。

禁止把 `D+ / D-` 写成 correspondence correct/incorrect。边界兼容不能证明内部点对应关系正确。

主要机制量：

- `P(D+ -> R-)`：已有 anatomy compatibility 被丢失。
- `P(D- -> R+)`：已有 anatomy incompatibility 被恢复。

主要 case outcome：

`Delta Dice_R = Dice_R - Dice_descriptor`。

主分析只问：lost rate 是否对应更低的 Delta Dice，以及 recovered rate 是否对应更高的 Delta Dice。绝对 Dice 关系只作为 secondary report。

## 同步阶段和剂量关系

runner 强制完整运行：

- V2 / Anchor1 / Strong @2500
- V2 / Anchor1 / Strong @5000

并生成跨阶段汇总。V2 -> Anchor1 -> Strong 的 lost、recovered、Delta Dice 剂量趋势会显式报告；单一阶段的现象不称为稳定机制。

## 安全与统计

- checkpoint 内协议、shared step0、LDM/descriptor provenance 必须一致。
- 实际运行时 LDM、parent descriptor、kill descriptor 文件 SHA256 必须与 checkpoint 记录逐项一致。
- endpoint 越界不删除，采用裁剪后的边界距离加图外欧氏惩罚。
- 分母为0的 transition rate 写为 NaN，相关性自动排除并报告 valid pairs。
- 置信区间按19个 logical slices 聚类 bootstrap。
- NPZ保存 Fixed boundary `(y,x)`、descriptor endpoint 和三个模型 endpoint 坐标，可直接绘制空间热图。
- smoke test包含已知 `dx=+2 px` 平移，验证符号、dy/dx、pixel/normalized转换及 SpatialTransform warp 一致性。

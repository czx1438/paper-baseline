# Preserve vs Correct Utility Audit V1

V1.1在GPU推理完成后立即写出点级与pair级缓存，再进入OOF和bootstrap统计；utility与badness OOF predictor使用显式互斥分流，避免缺失字段混入另一标签集合。

## 问题

该审计不再预测 descriptor 自身是否 Good/Bad，而是预测同一 Fixed Heart boundary 点上应该保留 descriptor proposal，还是允许 V2 correction。

Primary utility：`delta = descriptor error - V2 error`。`delta >= 1 px` 为 Correct，`delta <= -1 px` 为 Preserve，其余为 Ambiguous并排除出二分类AUROC。Expected correspondence为primary，MAP为secondary。

## 输出

- `primary_expected_predictor_table.csv`：Badness AUROC与Utility AUROC/AUPRC并列。
- `utility_summary.json`：完整overall/large-motion结果、logical-slice bootstrap、OOF logistic upper bound。
- `utility_per_point.csv`：点级label与全部mask-free predictor。
- `utility_per_pair.csv`：每pair Preserve/Correct比例以及Anchor2-V2 Heart Dice差。

`quality_by_utility`提供 Good/Mid/Bad × Preserve/Correct/Ambiguous 二维表，重点看 Bad但仍应Preserve的比例。

Heart mask只用于boundary query、utility label与anatomy判卷；predictor不使用Heart或Liver mask，真实肝脏mask不是运行条件，patient4锁定。

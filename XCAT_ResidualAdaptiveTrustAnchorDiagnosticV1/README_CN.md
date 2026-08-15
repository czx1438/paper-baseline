# Residual-Adaptive Trust Anchor Diagnostic V1

纯离线、无训练诊断。对 V2/Anchor1/Strong 的 step2500 和 step5000，在 patient2 固定171对上计算：

`r(x) = ||d_pred(x) - d_desc(x)||_2`

GT Heart boundary仅用于把 Expected descriptor 点事后定义为 Good `<2px`、Mid `2-8px`、Bad `>8px`。主要检验 `AUROC(-r, Good vs non-Good)`。

同时按每个 direction 的完整 Anchor valid domain（foreground、candidate-valid、descriptor endpoint in-bounds）计算 `tau=median(r)`，并审计 `exp(-(r/tau)^2)`。该附加项仍是离线统计，不训练、不求梯度。

输出：

- `residual_trust_summary.json`
- `residual_trust_per_pair.csv`

JSON 同时报告 pooled AUROC，以及按19个 logical slices 的 macro AUROC和cluster bootstrap CI。patient4保持封存。

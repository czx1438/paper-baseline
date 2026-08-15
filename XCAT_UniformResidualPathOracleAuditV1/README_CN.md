# Uniform Residual Path Oracle Audit V1

仅使用 V2@5000，不训练、不读取 Anchor1/Strong。

对每个 patient2 pair：

`d_alpha = d_descriptor + alpha * (d_V2 - d_descriptor)`

固定扫描：`alpha = 0, 0.25, 0.5, 0.75, 1`。

- alpha=0：Expected descriptor。
- alpha=1：原始 V2@5000 displacement。
- 每个 alpha 使用同一 Moving Heart mask warp 到 Fixed grid。
- 第一裁判为 Heart Dice，同时输出 ASSD、HD95、centroid、neg_ratio、minJ。
- 每 pair 的 best alpha 并列时取最小 alpha。
- per-pair best alpha 是 oracle upper bound，不是可部署 selector。

## Endpoint hard contract

- alpha=0 必须与 Real-XCAT transition audit step5000 的 descriptor-only per-pair CSV一致。
- alpha=1 必须与 V2 `validation_step_005000.json` 一致。
- Dice/ASSD/HD95/centroid 最大误差不得超过 `1e-5`，否则立即停止，不输出机制结论。Topology随alpha完整报告，但不在不同差分实现之间强制bit-exact。

之所以不用旧 Descriptor-only headline，是因为旧结果是双向平均且 extraction seed namespace 不同；它不是 V2 validation 单向路径的 bit-exact reference。

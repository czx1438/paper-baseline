# Good Correspondence Retention Audit V1

在 patient2 的固定 171 个 validation pairs 上，检查 V2 与 V2+Anchor 是否保留 descriptor 已经正确的 Heart boundary correspondence，并纠正严重 outlier。Heart mask 只负责判卷。

由 descriptor endpoint boundary error 固定分组：Good `<2 px`，Bad `>8 px`。V2 与 V2+Anchor 必须使用同一批点。Expected offset 是 primary（Anchor1 的真实监督目标），MAP 是 secondary。

Good 组报告 boundary error、`<2 px` 保留率和恶化到 `>8 px` 的比例。Bad 组报告 boundary error、改善比例及救回到 `<8 px`/`<2 px` 的比例。另报 Heart Dice、ASSD、HD95、centroid，分 overall 与固定 large-motion Q4，并做 logical-slice clustered bootstrap。

端点出界不会被删除：错误为裁剪端点的 boundary distance 加出界距离，避免通过 OOB 获得虚假改善。

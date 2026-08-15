# XCAT / LDM-Morph 研究交接入口（2026-08-15）

新会话开始工作前，必须依次阅读：

1. `CURRENT_STATE.md`
2. `EXPERIMENT_REGISTRY.md`
3. `CODE_FILE_MAP.md`
4. `SERVER_ASSET_REGISTRY.md`
5. `VERIFICATION_CHECKLIST.md`

## 当前唯一优先任务

运行并分析 **Uniform Residual Path Oracle Audit**，只比较：

`Descriptor -> V2@5000`

定义：

`d_alpha = d_descriptor + alpha * (d_v2 - d_descriptor)`

固定 `alpha = 0, 0.25, 0.5, 0.75, 1.0`。不训练，不加入 Anchor1/Strong，不使用 Heart mask 选择 alpha。Heart mask只做离线判卷。

必须先通过两个 endpoint hard checks：

- `alpha=0` 精确复现同协议 descriptor-only anatomy 指标。
- `alpha=1` 精确复现 V2@5000 validation 指标。

任一误差超过 `1e-5` 就停止，不解释结果。

## 三条不可违反的事实

1. 真实 XCAT phase pair 没有 point-to-point DVF GT。Heart/Liver mask只能判断 anatomy compatibility，不能把 boundary proximity 称为 correspondence correctness。
2. 真实 SEY 肝脏没有可用 GT mask。任何面向真实肝脏的方法都不能依赖 Heart/Liver mask作为输入、selector或训练监督。
3. correspondence 与 registration pull displacement 均定义在 Fixed 网格：`x_moving = x_fixed + d(x_fixed)`，通道顺序 `[dy, dx]`。

## 新会话执行纪律

- 修改前先读对应实验目录中的训练脚本、common、model、runner、README和smoke test。
- 不凭目录名猜 checkpoint；读取 checkpoint 的 `step`、`method`、SHA/protocol。
- 不把 synthetic known-DVF 结论直接当作 real-XCAT motion GT 结论。
- 不解封 patient4；开发与诊断只用 patient2。
- 不先训练5000步。先完成当前 oracle audit，再按结果决定路线。
- 服务器命令不要使用会因普通检查失败直接关闭终端的顶层 `set -euo pipefail`。runner可以保留严格失败，但外层必须打印退出码并保持终端。


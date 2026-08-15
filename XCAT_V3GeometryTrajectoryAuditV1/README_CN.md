# V2/V3 Geometry Trajectory Audit V1

同一套 patient2 171-pair validator 在每个真实存在的同步 checkpoint 上评估：

- V2
- V3 geometry ON
- V3 geometry OFF（仅推理时将 geometry embedding 置零）

`V3-OFF - V2` 衡量截至该步已经积累的共享参数训练轨迹差异；`V3-OFF - V3-ON` 衡量当前 geometry message 的即时前向作用。

缺失 checkpoint 只记录为 unavailable，绝不使用相邻步数替代。Heart mask 只用于 validation judge，patient4 不读取。

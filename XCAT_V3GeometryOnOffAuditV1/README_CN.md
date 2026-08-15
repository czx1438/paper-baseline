# V3 Geometry ON/OFF 双前向诊断

同一个 V3 checkpoint 在 patient2 固定171对上推理两次。ON保持原模型；OFF仅用 forward hook 将 `geometry_embedding` 输出清零。模型参数、attention、decoder、噪声、pair顺序均不改变。

- OFF显著优于ON：当前 geometry message 的前向值直接有害。
- OFF约等于ON且二者都低：geometry梯度已经改变共享attention/decoder的训练轨迹。
- OFF更差：geometry message当前有直接收益，低性能来自其他训练轨迹或整体优化问题。

输出 `geometry_on_off_summary.json`，其中包含整体、large-motion与171个逐pair结果。Heart/Liver mask只用于validation判卷，不进入模型。

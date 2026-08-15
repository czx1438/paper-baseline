# 新会话代码修改核对表

## 科学协议

- [ ] patient4锁定。
- [ ] real XCAT没有point-to-point DVF GT。
- [ ] mask只用于judge（除明确oracle）。
- [ ] large-motion阈值固定`21.540577046975454`。
- [ ] 同步比较使用相同步数、pair、seed和validator。

## 几何

- [ ] Fixed-to-Moving pull field。
- [ ] `[dy,dx]`。
- [ ] normalized/native px转换正确。
- [ ] 已知`+2px x`平移smoke提高warp Dice，`-2px`变差。
- [ ] no-valid/OOB不会产生伪message。

## Provenance

- [ ] 读取checkpoint `step/method`。
- [ ] runtime LDM/descriptor SHA与checkpoint一致。
- [ ] 公平训练的shared step0公共参数逐tensor一致。
- [ ] descriptor加载`continued_control`。

## 统计

- [ ] exact top-k处理ties。
- [ ] logical-slice clustered bootstrap。
- [ ] denominator为0返回NaN并报告valid pair数。
- [ ] outcome使用`DeltaDice=model-descriptor`。
- [ ] overall/large-motion分别报告。

## Uniform Residual Oracle

- [ ] alpha仅`0,.25,.5,.75,1`。
- [ ] alpha0复现descriptor reference，误差`<=1e-5`。
- [ ] alpha1复现V2 reference，误差`<=1e-5`。
- [ ] endpoint失败立即停止。
- [ ] best alpha是oracle，不是可部署selector。

## 工程

- [ ] `python -m py_compile`通过。
- [ ] smoke test通过。
- [ ] `bash -n`通过。
- [ ] runner打印import真实路径。
- [ ] 外层命令打印exit code并保持终端。

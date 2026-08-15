# 实验登记表

| 路线 | 状态 | 作用 | 代码目录 |
|---|---|---|---|
| Original | 已完成5000 | 无Anchor历史基线 | `XCAT_CrossScaleCorrespondenceLGCARegistrationV1` |
| V2 | 已完成5000 | 多尺度correspondence + Swin，无EPE | `XCAT_CrossScaleDiffusionAnchorLWCAV2` |
| Anchor1 | 已完成5000 | Dense Expected descriptor EPE | `XCAT_V2AnchorFromScratchV1` |
| Anchor2 | 已完成/未胜出 | Entropy weighted EPE | `XCAT_V2EntropyAwareAnchorFromScratchV1` |
| Hard/Absolute | 已完成 | entropy公式因果实验 | `XCAT_V2EntropyFormulaKillV1` |
| Strong/Shuffle | 已完成5000 | EPE dose与wrong geometry | `XCAT_AnchorDoseShuffleAblationV1` |
| Good/Mid/Bad | 已完成 | preserve-correct机制 | `XCAT_AnchorDoseShuffleGoodMidBadAuditV1` |
| V3.1 geometry | 非当前主线 | 显式attention geometry | V3相关源码/ZIP |
| Descriptor-only | 已完成 | 绕过registration测anatomy | `XCAT_DescriptorOnlyAnatomyAuditV1` |
| Good retention | 已完成 | geometry保留/纠正 | `XCAT_GoodCorrespondenceRetentionAuditV1` |
| Utility | 已完成 | Preserve/Correct mask-free evidence | `XCAT_PreserveVsCorrectUtilityAuditV1` |
| Reliability head | 已完成/未放行 | Entropy+Cycle transfer | `XCAT_EntropyCycleReliabilityHeadV1` |
| Real transition | 已实现 | D+/D-到R+/R-与DeltaDice | `XCAT_RealAnatomyTransitionAuditV1` |
| Uniform residual oracle | 当前优先 | V2方向是否正确但过冲 | `XCAT_UniformResidualPathOracleAuditV1` |

## 禁止混淆

- V2不是Anchor2；V2默认无EPE。
- Anchor1是未加entropy权重的dense EPE。
- Strong是Anchor1权重2倍，不是新网络。
- anatomy-compatible不等于point correspondence正确。
- synthetic GT-DVF不能替代真实XCAT point GT。


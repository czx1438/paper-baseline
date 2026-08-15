# 代码地图

## 必须上传

核心模型/训练：

- `XCAT_CrossScaleDiffusionAnchorLWCAV2/`
- `XCAT_V2AnchorFromScratchV1/`
- `XCAT_V2EntropyAwareAnchorFromScratchV1/`
- `XCAT_V2EntropyFormulaKillV1/`
- `XCAT_AnchorDoseShuffleAblationV1/`

关键诊断：

- `XCAT_AnchorDoseShuffleGoodMidBadAuditV1/`
- `XCAT_DescriptorOnlyAnatomyAuditV1/`
- `XCAT_GoodCorrespondenceRetentionAuditV1/`
- `XCAT_PreserveVsCorrectUtilityAuditV1/`
- `XCAT_FrozenDescriptorEvidenceAuditV1/`
- `XCAT_EntropyCycleReliabilityHeadV1/`
- `XCAT_ResidualAdaptiveTrustAnchorDiagnosticV1/`
- `XCAT_RealAnatomyTransitionAuditV1/`
- `XCAT_UniformResidualPathOracleAuditV1/`

避免重复旧路的V3诊断：

- `XCAT_V3GeometryOnOffAuditV1/`
- `XCAT_V3GeometryTrajectoryAuditV1/`
- `XCAT_V3GoodMidBadSynchronizedAuditV1/`

## 修改代码前读取顺序

1. runner；2. 主Python；3. imported common/runtime；4. model；5. smoke；6. README/contract；7. baseline protocol/checkpoint metadata。

严禁只复制audit脚本后依赖项目根目录里碰巧同名的旧模块。runner必须打印模块真实导入路径。

小结果文件如`summary.json/per_pair.csv/protocol.json`可提交；不要提交`.pth/.ckpt`、大体积`.npz/.npy`、数据集或完整日志。


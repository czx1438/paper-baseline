# 服务器资源登记

## 环境

- Repo：`/root/autodl-tmp/LDM-Morph-main/LDM-Morph-main`
- Env：`/root/autodl-tmp/ldmmorph_env`
- Data：`./xcat_data`
- Masks：`./ldm/data/coronal_slice_npz`
- LDM config：`./configs/latent-diffusion/xcat_no_motion.yaml`
- LDM ckpt：`./logs/2026-07-10T23-15-21_xcat-ldm-block0135_vq23/checkpoints/last.ckpt`

## Descriptor

- Parent：`./logs/XCAT_GeometryDescriptorStageA1V1_1/checkpoints/best_validation.pth`
- Formal：`./logs/XCAT_EquivariantCountDescriptorKillV1/checkpoints/best_candidate_validation.pth`
- Audit：`./logs/XCAT_EquivariantCountDescriptorKillV1/audit_fixed_step/summary.json`
- 正式分支必须是`continued_control`，不能误取`equivariant_count`。

## Registration

- Original：`./logs/XCAT_SwinQueryCorrespondenceLWCAV1_1_dual_gpu/original_lgca/`
- V2：`./logs/XCAT_CrossScaleDiffusionAnchorLWCAV2/v2_swin_context_r1/`
- Anchor1：`./logs/XCAT_V2AnchorFromScratchV1/v2_swin_context_r1/`
- Anchor2：`./logs/XCAT_V2EntropyAwareAnchorFromScratchV1/`
- Strong/Shuffle：必须用`find`与protocol确认，不凭记忆拼路径。

## 当前Oracle

- V2@5000：`./logs/XCAT_CrossScaleDiffusionAnchorLWCAV2/v2_swin_context_r1/step_005000.pth`
- V2 reference：同目录`validation_step_005000.json`
- alpha0 reference：Real-XCAT transition step5000的`per_pair.csv`
- ZIP：`XCAT_UniformResidualPathOracleAuditV1_Code.zip`
- ZIP SHA256：`6F503D68BB0EE45E008362D345729C923AD2668F3DD4C4D1882A0621F89C19DB`

发现路径：

```bash
find ./logs -type f \( -name 'step_005000.pth' -o -name 'validation_step_005000.json' -o -name 'per_pair.csv' \) | sort
```

读取checkpoint metadata：

```bash
python - <<'PY'
import torch
for p in [
 './logs/XCAT_CrossScaleDiffusionAnchorLWCAV2/v2_swin_context_r1/step_005000.pth',
 './logs/XCAT_V2AnchorFromScratchV1/v2_swin_context_r1/step_005000.pth',
]:
    x=torch.load(p,map_location='cpu')
    print(p, x.get('step'), x.get('method'))
PY
```


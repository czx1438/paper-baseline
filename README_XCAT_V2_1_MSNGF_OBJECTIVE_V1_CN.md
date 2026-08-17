# XCAT Candidate-Aware Residual Router V2.1 + MS-NGF Objective V1

## 科学变量

此包**不修改模型结构**。`TransModels/XCATCandidateAwareResidualRouterV2_1.py` 必须保持 SHA256：

`efdb7efd81ceb1b2cb2bfe9d97a11b77aa668bc4841ba69ecff674ab1a027d69`

原 V2.1 训练源码也必须保持：

`7c21076feaae8a1939c8cf74f4727cd2d25d4e09b77f01a94f931475ca8f3532`

唯一训练变量：

`L_new = L_V2.1 + geo_w * mean_pair(MS-NGF(target, final_warped, body_mask(target)))`

MS-NGF 定义直接复用 proxy-gradient diagnostic 中已经运行的同一个
`xcat_proxy_gradient_alignment_common_v1.py`，并锁死：

- scales = `(1, 2, 4)`
- eta = `0.01`
- equal-weight scale mean
- sign-invariant NGF
- mask = 由 fixed/target intensity 产生的 body mask
- Heart/Liver mask 不进入训练 objective

## 运行保护

训练启动前会验证：

1. 当前分支；
2. 指定 Python 环境；
3. V1/V2.1/Anchor 历史源码 SHA；
4. 原 V2.1 checkpoint/初始化协议；
5. proxy diagnostic `summary.json` 的版本、patient4 lock；
6. 1000/2500/4000/5000 × overall/large-motion 共 8 个比较中，MS-NGF-NCC 的 bootstrap 95% CI 下界必须全部 > 0；
7. MS-NGF 源码 SHA 与诊断时完全相同；
8. step0 仍走原 V2.1 的 171-pair validation preflight。

`GEO_W` 故意没有默认值，避免正式训练误用权重。

## 建议使用顺序

先用相同 shared step0 做 1250-step calibration：

```bash
RUN_MODE=pilot GEO_W=0.15 bash run_xcat_candidate_aware_residual_router_v2_1_ms_ngf_objective_v1.sh
RUN_MODE=pilot GEO_W=0.4  bash run_xcat_candidate_aware_residual_router_v2_1_ms_ngf_objective_v1.sh
RUN_MODE=pilot GEO_W=0.7  bash run_xcat_candidate_aware_residual_router_v2_1_ms_ngf_objective_v1.sh
```

选定一个权重以后，正式从 shared step0 训练 5000 steps：

```bash
RUN_MODE=formal GEO_W=<LOCKED_WEIGHT> bash run_xcat_candidate_aware_residual_router_v2_1_ms_ngf_objective_v1.sh
```

不要从 V2.1 的 1000/2500/4000/5000 checkpoint continuation 作为正式主对照。

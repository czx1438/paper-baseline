# XCAT Candidate-Aware Residual Router V2.1

## 1. 这版只回答一个问题

V1 已经有 4 个 correction experts，而且 privileged safe oracle 证明：**同一组 experts 在更合适的空间 routing 下可以大幅提高 Heart Dice**。随后 Nested Interaction Audit V2 又证明，在完整留出 logical slice 的 OOF 诊断中，`context × correct expert proposal` 对 privileged routing utility 的预测能力稳定高于：

1. 仅 state/context；
2. state + proposal 但没有 interaction；
3. 同容量、但把 expert 与 proposal 对应关系打乱的 shuffled interaction。

因此 V2.1 不再改 Base、不换 experts、不改 correspondence，也不加新的训练 loss。只做一个最小干预：

> 在 V1 原 state-only router 的 logits 上，增加一个 **zero-initialized candidate-aware residual logit**。

科学问题是：

> **如果 Router 不只知道“现在是什么状态”，还知道“每个 Expert 此刻准备怎么修”，能否在完全相同的 mask-free registration loss 下更充分利用已经存在的 expert basis？**

---

## 2. V1 原 Router 在做什么

V1 最终 decoder 输出：

```text
x_dec: [B,32,H,W]，正式 XCAT H=W=512
```

Correction stem：

```text
x_dec -> R_corr: [B,64,H,W]
```

4 个 Expert 都看完整 `R_corr`：

```text
Y_k = Expert_k(R_corr)
Y_k: [B,64,H,W], k=1..4
```

V1 state router：

```text
[x_dec, R_corr] -> router_context
adaptive avg pool -> 16x16
router_body -> S: [B,32,16,16]
router_logits -> z_state: [B,4,16,16]
softmax -> p_state
```

因此 V1 的决策形式是：

\[
z_k^{state}(x)=f_k(S(x)).
\]

它知道当前位置的 registration state，却**没有显式看到当前这一次 Expert k 实际输出的 proposal `Y_k`**。

---

## 3. V2.1 增加了什么

### 3.1 Expert proposal 降到相同 16×16 routing grid

Expert outputs 仍然先完整计算：

\[
Y_k\in\mathbb R^{64\times512\times512}.
\]

然后只为 routing 决策做 average pooling：

\[
Y_k^{low}\in\mathbb R^{64\times16\times16}.
\]

注意：**真正被 mix 的仍然是 full-resolution `Y_k`**；低分辨率 proposal 只是给 Router 看。

### 3.2 对 Expert proposals 做 expert-centered

\[
\bar Y=\frac1K\sum_kY_k^{low},
\]

\[
D_k=Y_k^{low}-\bar Y.
\]

为什么用 `D_k`？因为 Router真正要判断的是：

> Expert k 相对其他 Expert 提出了什么特殊 correction？

如果四个 Expert 完全相同，那么 `D_k≈0`，Router 没有理由因为 candidate 内容而偏向其中某一个。

### 3.3 learned 8D projections

State：

\[
S:[B,32,16,16]\to C:[B,8,16,16].
\]

Candidate：

\[
D_k:[B,64,16,16]\to Q_k:[B,8,16,16].
\]

`candidate_rank=8` 直接对应 Nested Interaction Audit V2 中验证通过的 `state_pca_rank=8, proposal_pca_rank=8`。训练网络不用 PCA，而是用可学习的 1×1 Conv 做对应的低维投影。

### 3.4 真正的 context × candidate interaction

不是简单：

\[
[C,Q_k]
\]

而是显式构造：

\[
C\otimes Q_k\in\mathbb R^{8\times8}.
\]

展平得到 64 维，再保留 proposal 自身 8 维：

\[
\phi_k=[Q_k,\operatorname{vec}(C\otimes Q_k)]\in\mathbb R^{72}.
\]

所以每个 coarse cell、每个 Expert 都有 72D candidate-conditional feature。

共享一个 scalar scorer：

\[
r_k=w^T\phi_k+b.
\]

四个 Expert **共享同一个 `w`**，因此它学的是：

> “什么样的 proposal 在什么 context 下值得增加权重？”

而不是记住 “Expert 2 天生更好”。

### 3.5 residual，不替换 V1 Router

V2.1 最关键的结构：

\[
\Delta z_k=r_k-\frac1K\sum_jr_j,
\]

\[
z_k^{final}=z_k^{state}+\Delta z_k,
\]

\[
p_k^{final}=\operatorname{softmax}(z^{final})_k.
\]

因此它是严格 nested extension：

\[
\Delta z=0\Rightarrow V2.1=V1.
\]

这比重新做一个新 Router 更干净：如果 candidate 信息没用，模型可以把 residual 留在 0。

---

## 4. 为什么不是简单 concat？

上一版诊断已经暴露了这个数学问题。

如果共享线性 scorer 是：

\[
s_k=w_C^TC+w_Y^TY_k+b,
\]

那么同一 cell 的 `C` 对四个 Expert 完全一样。做 expert-relative comparison 或 softmax 时，公共项：

\[
w_C^TC+b
\]

会全部抵消。

所以它实际上不能表达：

> “同一个向右 correction，在 Heart boundary 是好 proposal，但在已经对齐的区域可能是坏 proposal。”

显式 `C ⊗ Q_k` 后，同一个 proposal 的 utility 可以随着 context 改变。这正是 Nested Interaction Audit V2 支持的部分。

---

## 5. 为什么 residual score head 要 zero-init？

`candidate_shared_score` 最后一层权重和 bias 全部初始化为 0。

因此 step0：

\[
\Delta z=0,
\]

\[
p^{final}=p^{state}.
\]

同时 V1 原来的 `correction_flow_head` 最后一层也是 zero-init，所以更外层：

\[
correction=0,
\]

\[
Final=Base.
\]

这提供两层 identity：

```text
candidate router residual = 0
        ↓
final router = V1 state router
        ↓
V1 correction flow = 0
        ↓
final registration = base registration
```

而且代码 smoke test 会验证：在相同 seed 下，V2.1 所有历史 V1 参数初始化 bit-exact 相同。

---

## 6. 梯度到底怎么流？

这是理解这版最重要的一部分之一。

### Step 1

由于 V1 correction-flow 最后一层还是 0：

```text
registration loss
      ↓
correction_flow_head 最后一层先收到梯度
      X
router / experts / candidate scorer 此时不会影响 Final
```

所以第一步首先把 correction 输出通路“打开”。

### correction flow 非零后

registration loss 开始能通过：

```text
Final deformation
   ↓
correction head
   ↓
expert mixture
   ↓
router probabilities
   ↓
state logits + candidate residual logits
```

此时 `candidate_shared_score` 虽然权重仍接近 0，但它本身开始收到梯度。

### candidate shared score 离开 0 后

才进一步出现：

```text
candidate score
   ↓
72D interaction feature
   ├── state projection 32→8
   └── proposal projection 64→8
```

所以训练启动是逐层 bootstrap：

1. correction flow head；
2. candidate scalar scorer；
3. state/proposal projections。

训练日志特意记录：

```text
candidate_score_grad_norm_raw
candidate_projection_grad_norm_raw
state_router_grad_norm_raw
expert_grad_norm_raw
```

用于确认这个过程真的发生。

---

## 7. Loss 有没有改？

**没有。**

这点是本实验最重要的因果控制之一。

仍然是 V1：

\[
L=L_{reg}(d_{final})+\lambda_A(t)L_{anchor}(d_{base},d_{desc}).
\]

`L_reg` 仍包含历史 image / latent / smooth / inverse 协议；descriptor EPE 仍只监督 Base，并且保持 Strong-dose 2× Anchor1；Final 没有 descriptor EPE。

没有：

- Heart Dice training loss；
- Heart mask 输入；
- Liver mask 输入；
- oracle gate supervision；
- expert balance loss；
- diversity loss；
- 新的 equivariance loss。

因此如果 V2.1 比 V1 好，第一解释是：

> **更好的 candidate-conditioned routing architecture 在相同 mask-free objective 下利用了更多 correction basis。**

如果它不涨，而 diagnostic 又确定 interaction observable，那么下一嫌疑才是 objective alignment。

---

## 8. 新增参数有多少？

只有 857 个：

```text
state projection:    32 -> 8 : 264 params
proposal projection: 64 -> 8 : 520 params
shared score:         72 -> 1:  73 params
--------------------------------
total:                         857 params
```

原 V1 correction operator 约 234,950 params，V2.1 correction operator 约 235,807 params。

因此性能变化很难被解释成“单纯堆了很多容量”。

---

## 9. 训练中新增的重要日志

### 原 V1 final router

```text
router_entropy
router_max_probability
router_spatial_std
router_tv
expert_usage_0..3
```

### V1 state-only router（candidate residual 加之前）

```text
state_router_entropy
state_router_max_probability
state_router_spatial_std
state_router_tv
state_expert_usage_0..3
```

### candidate residual 的实际作用大小

```text
candidate_delta_logit_rms
candidate_delta_logit_abs_mean
candidate_delta_logit_max_abs
final_vs_state_router_l1
```

其中最容易理解的是：

\[
L1=\sum_k|p_k^{final}-p_k^{state}|.
\]

`final_vs_state_router_l1=0` 表示 candidate branch 完全没改变 routing。

### interaction feature 数值尺度

```text
candidate_state_projection_rms
candidate_proposal_projection_rms
candidate_interaction_feature_rms
```

用于排查 interaction 表征是否爆炸/塌缩。

### 梯度启动

```text
candidate_score_grad_norm_raw
candidate_projection_grad_norm_raw
state_router_grad_norm_raw
expert_grad_norm_raw
```

---

## 10. Validation 怎么比较

仍然 patient2，171 pairs；patient4 锁死。

每 1250 step 自动同步比较：

1. 当前 V2.1；
2. V1 rerun 同 step；
3. Strong 同 step。

重点字段：

```text
heart_dice
large_motion_heart_dice
gain_final_vs_v1_synchronized
large_motion_gain_final_vs_v1_synchronized
gain_final_vs_strong_synchronized
```

同时继续看 topology：

```text
neg_ratio
folds
min_jac
```

以及 routing mechanism：

```text
final_vs_state_router_l1
candidate_delta_logit_rms
router_spatial_std
state_router_spatial_std
```

---

## 11. 成功/失败分别意味着什么

### A. V2.1 > V1，尤其 large-motion 明显提高

支持：

> 当前 Expert basis 本身已有能力；显式 context×candidate routing 能回收其中一部分。

下一步应重新跑 privileged safe oracle，看 learned→oracle headroom 是否缩小。

### B. candidate branch 明显改变 routing，但 Dice 不涨

例如：

```text
final_vs_state_router_l1 ↑
candidate_delta_logit_rms ↑
Heart Dice ≈ V1
```

说明 candidate branch 学会“动”，但当前 mask-free loss 没有把它教到 anatomy-aligned 方向。

此时 objective alignment 优先级大幅上升。

### C. candidate branch 几乎一直不动

```text
candidate_delta_logit_rms ≈ 0
final_vs_state_router_l1 ≈ 0
```

先查梯度 bootstrap：

```text
candidate_score_grad_norm_raw
candidate_projection_grad_norm_raw
```

若长期为 0，是实现/优化通路问题；不能直接否定科学方向。

### D. Router 动了、Dice涨了、topology坏了

则 routing 方向有价值，但 correction 安全约束不够，需要进一步 topology-aware constraint；不能把收益直接当最终结果。

---

## 12. 运行

ZIP 直接解压到固定项目根目录：

```bash
cd /root/autodl-tmp/LDM-Morph-main/LDM-Morph-main
unzip -o XCAT_CandidateAwareResidualRouterV2_1_Code.zip -d .
```

先跑 1250 pilot：

```bash
nohup env \
DEVICE=0 \
RUN_MODE=pilot \
SAVE_ROOT="./logs/XCAT_CandidateAwareResidualRouterV2_1_Pilot" \
bash run_xcat_candidate_aware_residual_router_v2_1.sh \
> candidate_router_v2_1_pilot.log 2>&1 &

echo $! | tee candidate_router_v2_1_pilot.pid
```

正式 5000：

```bash
nohup env \
DEVICE=0 \
RUN_MODE=formal \
SAVE_ROOT="./logs/XCAT_CandidateAwareResidualRouterV2_1" \
bash run_xcat_candidate_aware_residual_router_v2_1.sh \
> candidate_router_v2_1_5000.log 2>&1 &

echo $! | tee candidate_router_v2_1_5000.pid
```

监控：

```bash
tail -f candidate_router_v2_1_5000.log
```

---

## 13. 自动保护

正式训练前会检查：

- 固定项目根目录；
- Git branch；
- 历史 V1 model/train/anchor source SHA；
- 正式 V1 rerun@5000 checkpoint SHA；
- Nested Interaction Audit V2 版本、sample contract 和关键 CI；
- patient4 lock；
- Anchor1 calibration reproduction；
- step0 Final=Base；
- step0 final-router=state-router；
- candidate delta logits=0；
- architecture smoke 中 V2.1 common V1 initialization bit-exact；
- zero candidate branch 下 common gradients 与 V1 一致。

因此这不是“换个 Router 随便训”，而是一个尽量单变量、可解释的正式机制实验。

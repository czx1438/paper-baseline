# 当前研究状态

## 数据、协议与坐标

- 训练 patients：`0,1,3,5`；开发 judge：`2`；锁定测试：`4`。
- patient2 validation：`19 slices x 9 phases = 171 pairs`，Fixed 为 phase0。
- large-motion 阈值固定为 `21.540577046975454 px`。
- correspondence 与 registration pull field 均定义为 `x_moving=x_fixed+d(x_fixed)`，通道 `[dy,dx]`。
- descriptor resize 后为 native pixels；normalized flow 转 pixel 使用 `(H-1)/2,(W-1)/2`。
- 真实 XCAT pair 没有 point-to-point DVF GT；mask只能判断 anatomy compatibility。
- 真实 SEY 肝脏没有可用GT mask，最终方法不能依赖器官mask。

## 主模型

- Original：历史无Dense EPE基线，服务器 `logs/XCAT_SwinQueryCorrespondenceLWCAV1_1_dual_gpu/original_lgca/`。
- V2：Scale2(r3)->Scale1(r1)->Scale0(r1)，Swin Context Query，无Dense EPE。
- Anchor1：V2 + detached Expected descriptor native-pixel EPE；500-step warmup；max weight `0.002781779735997519`。
- Anchor2：entropy weighted EPE，没有稳定超过Anchor1。`sum(r*e)/sum(r)`不会真正降低整张困难pair的Anchor强度。
- Strong：Anchor1权重2倍。
- Shuffle：结构保持但空间错位的wrong-geometry control，不是pixel-random noise。

5000步同步结果：

| Method | Heart Dice | Large-motion Dice |
|---|---:|---:|
| Original | 0.676018 | 0.613590 |
| V2 | 0.672914 | 0.608179 |
| Anchor1 | 0.678520 | 0.623332 |
| Strong | 0.680516 | 0.624288 |
| Shuffle | 0.667992 | 0.601334 |

## Preserve-Correct 机制

| Method | Good preserve | Mid improve | Bad improve |
|---|---:|---:|---:|
| Original | 0.791389 | 0.662557 | 0.745788 |
| V2 | 0.765885 | 0.701628 | 0.781651 |
| Anchor1 | 0.822360 | 0.663196 | 0.755463 |
| Strong | 0.829281 | 0.642660 | 0.728996 |
| Shuffle | 0.739182 | 0.681243 | 0.777926 |

结论：正确EPE形成明确的 preserve-correct trade-off。Anchor越强，已有好geometry保留越多，但Mid/Bad correction下降；错误correspondence的Shuffle破坏preservation并降低Dice。

## 已探索但未成为主线

- SoftDice / motion-weighted NCC：只有约1 Dice point量级的小提升。
- Mask-free structural/gradient target：未稳定产生接近Heart Dice loss的梯度。
- Entropy+Cycle：synthetic locked AUROC约0.967、large约0.923；但patient2 anatomy上不超过entropy，说明synthetic EPE badness不等于real anatomy harm。
- V3 explicit attention geometry：ON/OFF即时差异很小，主要差异来自共享训练轨迹；没有证据继续放大。
- Alternate path/residual：存在局部有用方向，但风险定位到最终anatomy收益未闭环。

## Real-XCAT transition audit

- `D+`：descriptor endpoint到Moving Heart boundary `<2px`，只称anatomy-compatible。
- `D-`：`>=2px`；registration同理为`R+/R-`。
- Lost：`D+->R-`；Recovered：`D-->R+`。
- 主要outcome是 `DeltaDice=Dice_R-Dice_D`，不是最终绝对Dice。
- 同步检查2500和5000，避免训练阶段依赖。

## 当前唯一优先诊断

Uniform Residual Path Oracle，只用V2@5000：

`d_alpha=d_D+alpha*(d_V2-d_D)`，`alpha=[0,.25,.5,.75,1]`。

- 中间alpha大量获胜：V2方向有用但幅度过冲。
- alpha0大量获胜：V2方向经常有害。
- alpha1大量获胜：无明显uniform overshoot。
- alpha0/alpha1必须分别以`1e-5`容差复现descriptor/V2正式参考，否则停止。

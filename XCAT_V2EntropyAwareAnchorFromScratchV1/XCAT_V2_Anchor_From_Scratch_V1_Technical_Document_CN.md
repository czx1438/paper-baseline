# XCAT V2 Anchor From Scratch V1 技术文档

## 目标

与现有 V2 `0->5000` 做公平比较。两者加载同一个
`shared_random_step0_v2.pth`，并固定相同的模型、数据、噪声、边采样 seed、
图协议、优化器、学习率、验证节点和 SVF 设置。唯一变化是本方法增加 detached
correspondence-to-DVF Anchor EPE。

## 单位与方向

V2 correspondence 是 Fixed 网格到 Moving 采样位置的 `[dy, dx]` 特征像素位移。
SVF积分输出是 `align_corners=True` 的归一化 `[dy, dx]` pull displacement。
实现分别用 `(H-1)/2` 和 `(W-1)/2` 将预测场转换为原图像素，再与转换后的
correspondence计算EPE。方向一致，target明确detach。

## 有效区域

Anchor只在以下交集计算：Fixed empirical foreground、至少一个有效的fine
candidate、期望Moving采样终点位于图像内。人工Heart/Liver mask不进入训练。

## 权重冻结

共享step0下固定读取32个训练batch；每个batch分别计算候选权重：

`lambda_i = 0.10 * abs(old_loss_i) / anchor_epe_i`

最终冻结 `lambda_max = median(lambda_i)`，避免单个phase难度主导权重。

该值写入`anchor_weight_calibration.json`，不依据验证结果调参。校准不更新模型；
结束后重新加载bit-exact共享step0，并重置模型seed、数据seed、DataLoader和optimizer。
实际权重在前500步线性升至`lambda_max`，之后固定。

## 主要比较

固定step 1250/2500/3750/5000比较现有V2与V2-Anchor。主要终点为large-motion
Heart Dice/ASSD，其次为overall Heart Dice/ASSD；同时报告NCC、MSE、inverse RMS、
negative-Jacobian ratio、folds和minimum Jacobian。

每次固定171-pair validation同时报告`anchor_epe_px`、目标/预测位移幅度和有效率；
large-motion Q4自动产生对应的`large_motion_anchor_*`字段。这些指标只用于机制审计，
不参与反向传播或checkpoint选择。它们区分“网络没有服从correspondence”与
“已经服从correspondence但解剖指标没有改善”。

## 核心文件

- `train_xcat_cc_lwca_v1.py`：V2结构与原训练循环，仅增加Anchor loss、step1校准和warmup。
- `xcat_cc_lwca_common_v1.py`：V2三级correspondence与候选有效性。
- `run_xcat_v2_anchor_from_scratch_v1.sh`：正式单方法入口。
- `smoke_test_xcat_v2_anchor_coupling_v1.py`：非零normalized-to-pixel单位契约测试。

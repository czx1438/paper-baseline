# Entropy + Cycle Reliability Head V1

本诊断不训练 registration。它只训练一个冻结 descriptor 证据上的极小可靠性预测器，标签为 synthetic GT 定义的 `Bad: EPE > 8 px`。

## 预注册设计

- Train geometry IDs: `[171, 342)`，171 cases。
- Validation geometry IDs: `[342, 513)`，171 cases。
- Locked test geometry IDs: `[513, 684)`，171 cases。
- Primary Logistic: normalized entropy + `log(1 + cycle error)`。
- Upper-bound MLP: `2 -> 16 -> 8 -> 1`，使用同样两个输入。
- Secondary Logistic: primary 两项 + Scale2 edge risk。
- 标准化参数只由 train 计算；epoch 只由 validation BCE 选择。
- 模型和 SHA256 manifest 保存完成后，程序才读取 locked test。
- patient2 Heart boundary 只作 anatomy judge；patient4 不读取。

## 判定

主 Logistic 必须在 locked synthetic test 上同时优于 Entropy 和 Cycle，并在 patient2 anatomy judge 上优于 Entropy。正式 `continue_to_anchor_utility_bridge` 使用按 geometry/slice-phase 聚类的配对 AUROC 差值 95% CI，而非把像素当独立样本。

输出目录包含冻结 head、train/val/test evidence、完整 summary 和运行日志。

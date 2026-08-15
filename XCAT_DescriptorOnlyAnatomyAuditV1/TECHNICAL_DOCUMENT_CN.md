# Descriptor-only Organ-Level Anatomy Audit V1

本审计冻结PET-LDM与continued-control Geometry Descriptor，完全绕过registration decoder和SVF。V2的Scale2→Scale1→Scale0 correspondence直接用于Heart mask与边界审计。

同时比较Expected offset与MAP offset。两者均从Scale0 feature-pixel严格转换到native pixel，再转换为SpatialTransform的normalized pull displacement。

输出包括：

- descriptor直接warp Heart mask后的Dice、ASSD、HD95和centroid；
- Fixed→Moving与独立Moving→Fixed的Heart endpoint hit rate；
- 双向Heart boundary endpoint mean/median/P95距离；
- endpoint有效率与offset幅度；
- all、large-motion Q4、面积比≥0.25及through-plane极端子集；
- logical-slice clustered bootstrap置信区间。

该审计只能验证器官归属及边界合理性，不能提供Heart内部点对点真实DVF。

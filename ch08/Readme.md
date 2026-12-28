# 万物 | 炼器  ——  寻源点位 Task-Aligned Assigner 与 ProbIoU

- [Task-Aligned Assigner 与 ProbIoU（一）](./Task-Aligned_Assigner与ProbIoU（一）.md)
  
  介绍Anchor-Free检测范式，OBB检测头的分类、位置和角度三分支设计，讲解DFL离散概率分布与边界距离预测，明确检测头的输出结构与通道组成。

- [Task-Aligned Assigner 与 ProbIoU（二）](./Task-Aligned_Assigner与ProbIoU（二）.md)

  详解 TAL 对齐度量：融合分类得分与非负 CIoU（侧重定位）动态评估候选锚点，并拆解基于高级索引、张量扩展与掩码筛选的 PyTorch 实现。

 - [Task-Aligned Assigner 与 ProbIoU（三）](./Task-Aligned_Assigner与ProbIoU（三）.md)

   解析TAL样本分配中的动态Top-k筛选与冲突裁决机制，通过几何约束、对齐度量和定位质量确定正样本及其唯一归属。

 - [Task-Aligned Assigner 与 ProbIoU（四）](./Task-Aligned_Assigner与ProbIoU（四）.md)

   提取目标类别和边界框，给正样本加上质量差异，一次分配的完整组装以及冲突裁决的实例。
   
 - [Task-Aligned Assigner 与 ProbIoU（五）](./Task-Aligned_Assigner与ProbIoU（五）.md)

   ……

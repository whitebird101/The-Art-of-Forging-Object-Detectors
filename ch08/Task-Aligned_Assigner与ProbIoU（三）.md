# 寻源点位（三）：Top-k 筛选、冲突裁决与训练目标

上一部分我们计算出了对齐度量`t`，每个候选锚点都有了一个分数。可分数本身并不能最终决定哪个锚点是正样本，正如上一节最后说的：
- 如果每个 GT 还是对应多个锚点，最终是全选还是选择其中一部分呢？选一部分的话该选择哪些呢？
- 如果同一个锚点被多个 GT 同时选中怎么办？
- 如何把最终的分配结果转换成每个锚点对应的类别和目标框？

这三件事目前还悬着呢。现在到了逐一解决他们的时候了。

## 8.3 动态 Top-K 与冲突解决

### 8.3.1 Top-k 筛选

对某个 GT（真实目标）来说，我们已经知道其对应各锚点的对齐度量得分`t`。下一步自然是按分数从高到低，选出排在前面的 Top-k 个，并将这些锚点标记为候选位置。本文参考`Ultralytics` 的实现，取 `topk = 10`，即取排名靠前的10个锚点，当然，这是一个经验数值。

随着训练过程的不断进行，模型输出的预测随之变化，各锚点的评分自然也同步变化。我们每次都选择其中评分最高的前`Top-k`个作为入选锚点，这就是**根据当前预测 动态选择锚点**的思路，`Top-k`的值不变，但每次训练产生的“入选锚点”是变化的，这就是"动态 Top-K"中“动态”的含义。

用一个简单的例子说明`Top-k`筛选的过程以及产的的结果。假设某个 GT 对应的 6 个锚点的评分如下（为方便说明，演示中使用 `topk = 3`）：

```text
锚点编号：   0     1     2     3     4     5
对齐度量： 0.02  0.08  0.01  0.05  0.03  0.00

topk = 3
选中的编号列表：      [1, 3, 4]
入选掩码：  [0, 1, 0, 1, 1, 0]”，
```
因为 `topk = 3`，所以我们选中评分最高的三个锚点，记录选中锚点的编号形成“选中的编号列表”，构造“入选掩码”，将选中锚点的位置填1，其余位置填0，这样做是为了维护掩码的形状，方便后续的张量运算。

总结一下`Top-k`筛选的思路，大致需要完成以下三步：

> 1、取出对齐度量得分最高的 k 个锚点的编号。
>
> 2、确定这些入选位置是否允许保留，例如填充 GT 的位置应当全部作废。
>
> 3、按最终确定保留的编号，把保留标志写回 `(B, G, A)` 的全零表，得到 Top-k 掩码。

如果你已经
思路清楚了，接下来就可以开始编码实现了。

在 `assigner.py` 的 `TaskAlignedAssigner` 类中加入 `select_topk_candidates`方法：

```python
def select_topk_candidates(self, metrics, mask_gt_valid=None):
    """
    为每个 GT 选择对齐度量最高的 Top-k 个锚点。

    参数:
        metrics:       (B, G, A)，锚点与 GT 的对齐度量
        mask_gt_valid: (B, G, 1)，GT 有效性掩码，True 表示真实目标，False 表示占位目标

    返回:
        mask_topk:     (B, G, A)，Top-k 候选锚点掩码
    """

    # 检查 Top-k 参数是否合法
    if not 1 <= self.topk <= metrics.shape[-1]:
        raise ValueError("topk 必须在 1 和锚点总数之间")

    # 1. 获取每个 GT 对齐度量最高的 K 个锚点
    topk_metrics, topk_idxs = torch.topk(metrics, self.topk, dim=-1, largest=True)

    # 2. 如果没有提供 GT 有效性掩码，则根据最高对齐度量判断
    if mask_gt_valid is None:
        mask_gt_valid = (topk_metrics.amax(dim=-1, keepdim=True) > self.eps)
    else:
        mask_gt_valid = mask_gt_valid.bool()

    # 3. 将 GT 有效性掩码扩展到 Top-k 维度
    topk_mask = mask_gt_valid.expand_as(topk_idxs)

    # 4. 创建全 False 的候选掩码
    mask_topk = torch.zeros_like(metrics, dtype=torch.bool)

    # 5. 将 Top-k 位置的有效标记写入对应锚点位置
    mask_topk.scatter_(
        dim=-1,
        index=topk_idxs,
        src=topk_mask
    )

    return mask_topk
```

大致的解释一下 `select_topk_candidates` 方法的具体代码：

###### 1、`metrics` 参数与 `Top-k` 合法性验证

`select_topk_candidates` 方法的参数 `metrics`，就是上一节 `get_box_metrics()` 方法的输出，形状为 `(B, G, A)`。

用个例子说明一下 `metrics` 的具体样子，可能更好理解。

假设 `metrics.shape = (2, 3, 6)`，表示一个批次包含 2 张图片，每张图片最多有 3 个 GT，每张图片有 6 个锚点。那么 `metrics` 中的数据可以表示为：

```text
metrics = [
    # 第1张图片
    [
        [0.12, 0.85, 0.36, 0.92, 0.55, 0.71],  # GT 0
        [0.76, 0.32, 0.91, 0.43, 0.65, 0.28],  # GT 1
        [0.00, 0.00, 0.00, 0.00, 0.00, 0.00]   # GT 2（占位）
    ],

    # 第2张图片
    [
        [0.45, 0.89, 0.23, 0.72, 0.56, 0.31],  # GT 0
        [0.00, 0.00, 0.00, 0.00, 0.00, 0.00],  # GT 1（占位）
        [0.00, 0.00, 0.00, 0.00, 0.00, 0.00]   # GT 2（占位）
    ]
]
```

这里为了便于理解，假设占位 GT 对应的对齐度量都是 0。

`select_topk_candidates` 方法首先检查了 `Top-k` 参数是否合法。通过 `metrics.shape[-1]` 获取锚点的数量， `Top-k` 必须在1和“锚点总数”之间取值，否则就要报错，这是工程上常用的防御性编程的方法，否则这里容易出现bug。`metrics.shape[-1]` 中使用 `-1` 而不是直接使用 `2`，是因为这样可以避免依赖张量具体有多少维度，更容易适应不同的代码结构。

###### 2、使用 torch.topk() 选择 Top-k 锚点

选择 Top-k 个锚点，是`select_topk_candidates`方法的核心。

`torch.topk()`是 PyTorch 的一个函数，作用是**从张量中找出指定维度上数值最大的 K 个元素，同时返回这些元素的数值和原始位置索引**，它有两个返回值：

-   `topk_metrics`：保存选出来的 K 个最大数值；
-   `topk_idxs`：保存这些数值在原始张量中的位置。

注意“原始张量中的位置”这个表述，`topk_idxs` 记录的是原始锚点的位置，而不是 Top-k 排序后的位置。

`torch.topk()` 中的参数 `dim=-1` 表示沿着最后一个维度进行 Top-k 选择。因为 `metrics` 的形状是 `(B, G, A)`，最后一个维度就是 A，即锚点维度。所以，这行代码的意思是：对于每张图片中的每一个 GT，分别从 A 个锚点中选出对齐度量最大的 K 个。

注意，不是把整张图片的所有 GT 混在一起排序，而是每个 GT 单独进行排序，这正是我们需要的。

`torch.topk()` 中的参数 `largest=True` 表示选择最大的 K 个数值。如果设置为 `False`，则会选择最小的 K 个数值。这里我们的目标是选出对齐度量最高的锚点，因此设置为 `True`。

###### 3、判断 GT 是否有效

还记得上一节说过的占位目标补齐吗？我们通过一个掩码张量 `mask_gt_valid` 来记录哪些是有效的目标。

如果用户提供了（通过参数传入）这个掩码，我们就使用用户传入的掩码来判断GT是否有效，如果用户没有传入，我们就自己写一个简单的算法来判断GT是否有效。

所有`select_topk_candidates`方法中判断 `GT` 是否有效的代码是：

```python
  if mask_gt_valid is None:
        mask_gt_valid = (topk_metrics.amax(dim=-1, keepdim=True) > self.eps)
    else:
        mask_gt_valid = mask_gt_valid.bool()
```

如果没有传入了 `mask_gt_valid`，我们通过PyTorch 的求最大值函数 `amax()` 检查每个 GT 对应的最高对齐度量是否大于一个很小的阈值 `eps` 来判断这个 `GT` 是否有效。参数 `dim=-1` 表示沿最后一个维度求最大值，即在每个 GT 的 K 个候选分数中找最大值，参数 `keepdim=True`表示保留被计算的维度，只是将这个维度的大小变为 1。保留这个维度是因为后面需要得到与 `mask_gt_valid` 一致的形状，方便进行后续操作。

为什么能够这样判断呢？

回想一下对齐度量的计算方法，无效GT的对齐度量都被置零了，只有有效GT的对齐度量t才有可能大于零。这里我们同时考虑计算机中的浮点数运算存在精度问题，没有直接让最大的对齐对量和0对比，而是设定了一个极小的值 `self.eps`，如果 GT 对应的最高对齐度量小于这个值，我们就认为这个GT是无效的。

至于为什么只检查 Top-k 中的最大值就够了，这个我们前面讲到类似问题的时候已经说过了，就不再啰嗦了。

如果已经传入了 `mask_gt_valid`，那么通过 `.bool()` 做一次类型转换操作，如果输入本身已经是布尔类型，那就保持原样，如果 `mask_gt_valid`还不是布尔类型，那么 `.bool()` 方法将非零数值转换为 `True`，将 `0` 转换为 `False`。

###### 4、将 GT 有效性掩码扩展到 Top-k 维度

如果对 `mask_gt_valid` 还有印象的话，应该记得它的形状是 `(B, G, 1)`，每个 GT 只用一个 `True` 或 `False` 表示是否有效，但是每个 GT 需要对应 K 个 `Top-k` 候选位置，所以我们需要把这个 GT 的有效性状态传递给它的 K 个候选位置，也就是要把 GT 有效性掩码扩展到 Top-k 维度。

我们使用PyTorch 提供的张量扩展方法 `expand_as()` 来完成这个操作。

`mask_gt_valid.expand_as(topk_idxs)` 可以理解为将 `mask_gt_valid` 扩展成与 `topk_idxs` 相同的形状。因为 `mask_gt_valid` 最后一个维度的大小是 1，而 `topk_idxs` 最后一个维度的大小是 K，所以可以把这个维度扩展到 K。例如最后一个维度 `[True]` 扩展后就变成 `[True, True, True]`。

###### 5、使用 scatter_() 将 Top-k 结果写入全false掩码张量

先通过 PyTorch 提供的创建张量方法 `torch.zeros_like()`，创建一个与指定张量形状相同的新张量。因为我们指定了数据类型是 `torch.bool`，所以所有元素被初始化为 `False`，指定的张量是 `metrics`，也就是创建了一个和 `metrics`形状一致的全 `False` 张量，因为我们最终想要得到的结果是一个和 `metrics` 形状一致张量。

还有一个点要注意一下，`zeros_like()` 默认会继承原张量所在的设备，因此如果 `metrics` 在 GPU 上，创建的 `mask_topk` 也会在 GPU 上，不需要手动进行设备转换。

有了这个全False的张量，接下来要做的是事情，就是把选中的 `Top-k` 个锚点的位置，写成 `True`就OK了。

pytorch提供的 `scatter_()` 方法，正是完成这个功能的。`scatter_()` 的作用可以简单理解为**根据指定的索引，将一个张量中的数据写入另一个张量的对应位置。**

```python
mask_topk.scatter_(dim=-1, index=topk_idxs, src=topk_mask)
```

`dim=-1` 表示沿最后一个维度，也就是锚点维度进行写入；`index=topk_idxs` 表示通过 `topk_idxs` 指定候选锚点在原始张量中的位置；`src=topk_mask` 表示通过 `topk_mask`指定每个 `Top-k` 位置应该写入 `True` 还是 `False`。

用一个例子来解释一下，可能更方便理解。

为方便说明，取 `B = 1, G = 2, A = 6, K = 3`，两个 GT 对应的 Top-k 索引为：

```text
topk_idxs = [
    [
        [3, 1, 5],
        [2, 4, 0]
    ]
]
```
GT 有效性掩码 `mask_gt_valid` 经过 `expand_as()` 扩展后为：

```text
topk_mask = [
    [
        [True, True, True],
        [False, False, False]
    ]
]
```

全 `False` 初始化后得到的张量 `mask_topk` 为:

```text
mask_topk = [
    [
        [False, False, False, False, False, False],
        [False, False, False, False, False, False]
    ]
]
```
现在执行 `scatter_()`

对于 GT0： `topk_idxs = [3, 1, 5],  topk_mask = [True, True, True]`，所以在 `mask_topk` 第1行（对应第GT0）的 3、1、5 号位置写入 True；

对于 GT1：`topk_idxs = [2, 4, 0], topk_mask = [False, False, False]`，所以 `mask_topk` 第2行（对应第GT1）对应位置写入 `False`，当然，由于 `mask_topk` 第2行原本就是全 False，因此 `mask_topk` 第2行结果不变。

最终，scatter_() 写入后， `mask_topk` 就变成了：

```text
mask_topk = [
    [
        [False, True, False, True, False, True],
        [False, False, False, False, False, False]
    ]
]
```
Top-k 候选锚点掩码就生成了。


### 8.3.2 Top-k 筛选 把 Top-k 与前面的粗筛接起来

前面，我们已经分别实现了三个方法：

-   `select_candidates_in_gts()`：根据锚点中心的位置进行几何粗筛；
-   `get_box_metrics()`：计算锚点与 GT 之间的对齐度量；
-   `select_topk_candidates()`：根据对齐度量，为每个 GT 选择 Top-k 个候选锚点。

这三个方法分别完成了样本筛选过程中的不同工作，但目前还是相互独立的。

接下来，我们要编写一个方法把这三个步骤串起来，结合 GT 有效性掩码，生成每个 GT 对应的初选正样本掩码。

这个方法就是 `get_pos_mask()`。它负责组织前面的筛选过程，为后续的冲突裁决做好准备。

在 `assigner.py` 的 `TaskAlignedAssigner` 类中继续加入 `get_pos_mask`方法。

```python
def get_pos_mask(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt):
    """
    生成尚未进行冲突裁决的初选正样本掩码。

    输入:
        pd_scores:  (B, A, nc)，预测类别分数，已经过 sigmoid
        pd_bboxes:  (B, A, 4)，预测框，xyxy 格式
        gt_labels:  (B, G, 1)，GT 类别编号
        gt_bboxes:  (B, G, 4)，GT 标注框，xyxy 格式
        anc_points: (A, 2)，锚点中心坐标
        mask_gt:    (B, G, 1)，GT 有效性掩码

    返回:
        mask_pos:     (B, G, A)，初选正样本掩码
        align_metric: (B, G, A)，对齐度量
        overlaps:     (B, G, A)，预测框与 GT 的 IoU
    """

    # 1. 获取 GT 有效性掩码
    mask_gt_valid = mask_gt.bool()

    # 2. 几何粗筛：判断锚点中心是否位于 GT 框内部
    mask_in_gts = select_candidates_in_gts(anc_points, gt_bboxes)

    # 3. 合并 GT 有效性和几何筛选结果
    mask_gt_valid_full = mask_gt_valid.expand_as(mask_in_gts)
    pair_mask = mask_in_gts & mask_gt_valid_full

    # 4. 计算对齐度量和 IoU
    align_metric, overlaps = self.get_box_metrics(pd_scores, pd_bboxes, gt_labels, gt_bboxes, pair_mask)

    # 5. Top-k 筛选
    mask_topk = self.select_topk_candidates(align_metric, mask_gt_valid=mask_gt_valid )

    # 6. 合并 Top-k 结果与几何筛选结果
    mask_pos = mask_topk & pair_mask

    return mask_pos, align_metric, overlaps
```

 `get_pos_mask()`的代码逻辑很清晰，核心逻辑是依次调用前面已经实现的三个方法，再将各个阶段的结果组合起来。
 
有几个张量操作的代码，简单解释一下。

###### 1、pair_mask：有效性和几何筛选的有机结合
 
`mask_gt_valid_full = mask_gt_valid.expand_as(mask_in_gts)`，现在我们知道，这是对`mask_gt_valid`张量进行扩展。`mask_in_gts` 的形状为 `(B, G, A)`，而 `mask_gt_valid` 形状为 `(B, G, 1)`，扩展完成后，两个掩码的形状都是 `(B, G, A)`，就可以进行逻辑与运算：

```python
pair_mask = mask_in_gts & mask_gt_valid_full
```

这里的 `&` 表示两个条件必须同时成立。最终得到的 `pair_mask` 记录了每一个 GT 与每一个锚点之间的配对是否有效：

-   GT 是真实目标，并且锚点位于 GT 框内部，结果为 `True`；
-   GT 是占位目标，**或者** 锚点位于 GT 框外部，结果为 `False`。

`pair_mask` 的形状为 `(B, G, A)`。它将 GT 有效性和几何筛选结合在了一起，后续计算对齐度量时就可以直接使用这个掩码，上一节，我们也提到了这个问题。

###### 2、`select_topk_candidates`中的有效性掩码与合并筛选

注意代码中 `select_topk_candidates` 方法传入的参数是 `mask_gt_valid`，而不是 `pair_mask`。最终得到的 `mask_topk` 形状为 `(B, G, A)`，表示每个 GT 对应有哪些锚点进入了 Top-k 选择。

不过，这里还需要注意一个问题：**Top-k 掩码只表示排名结果，并不保证所有入选锚点都通过了前面的几何筛选**。这是因为 `torch.topk()` 只负责按照数值排名，并不会自动忽略得分为 0 的位置。

例如，某个 GT 对应的对齐度量为：

```text
align_metric = [0.35, 0.21, 0.00, 0.15, 0.00, 0.00]
```

如果设置 `topk=4`，那么前三个正分位置一定会被选中，剩余的一个位置则可能从几个零分位置中选出。而这些零分位置可能对应位于 GT 框外部的锚点。

因此，Top-k 之后还需要进一步合并几何筛选结果：

```
mask_pos = mask_topk & pair_mask
```

这里再次使用逻辑与运算，将 Top-k 结果与前面的有效配对掩码 `pair_mask` 结合起来。只有同时满足以下三个条件，锚点才能被保留：

- 对应 GT 是真实目标；
- 锚点中心位于 GT 框内部；
- 锚点进入了 Top-k 选择。

还是通过一个例子来说明：

```text
mask_topk = [True, True, True, True, False, False]

pair_mask = [True, True, False, True, False, False]
```

两者进行逻辑与运算，得到：

```text
mask_pos = [True, True, False, True, False, False]
```

可以看到，虽然锚点 2 进入了 Top-k，但它位于 GT 框外，因此最终被排除。最终只有锚点 0、1、3 被保留，形成当前 GT 对应的初选正样本集合。

## 8.4 冲突解决

`get_pos_mask()`方法为每个 GT 找到了自己的初选正样本。但是这里还存在一个问题：**同一个锚点可能同时被多个 GT 选中。**

例如，两个目标距离比较近，甚至部分重叠，那么某个锚点就可能同时位于两个 GT 框内部，并且同时进入它们各自的 Top-k。

我们知道，一个锚点对应一组预测结果，最终只能分配给一个 GT，因此，在得到初选正样本之后，还需要进行一次冲突裁决，确定每个锚点最终归属于哪个 GT。

冲突裁决思路很直观：**统计每个锚点被选中的次数，如果一个锚点被多个 GT 同时选中，就将它分配给定位质量最高的 GT。**

在 `assigner.py` 中加入`select_highest_overlaps` 函数，注意它是一个**模块级函数**，放在 `TaskAlignedAssigner` 类外部，输入时请注意缩进。

```
def select_highest_overlaps(mask_pos, overlaps, n_max_boxes):
    """
    解决多个 GT 同时选中同一个锚点的冲突。

    输入:
        mask_pos:    (B, G, A)，初选正样本掩码
        overlaps:    (B, G, A)，定位质量分数
        n_max_boxes: G，每张图片补齐后的 GT 数量

    返回:
        target_gt_idx: (B, A)，每个锚点对应的 GT 编号
        fg_mask:       (B, A)，是否为正样本
        mask_pos:      (B, G, A)，冲突裁决后的正样本掩码

    要求:
        G > 0，A > 0，且 n_max_boxes 与 G 一致。
    """

    # 1. 确保初选掩码为布尔类型
    mask_pos = mask_pos.bool()

    # 2. 统计每个锚点被选中的次数
    assigned_count = mask_pos.sum(dim=1)

    # 3. 检查是否存在分配冲突
    if (assigned_count > 1).any():

        # 标记发生冲突的锚点，并扩展到 GT 维度
        mask_multi_gts = (assigned_count > 1).unsqueeze(1).expand(-1, n_max_boxes, -1)

        # 4. 找出每个锚点对应的最高定位质量 GT
        max_overlaps_idx = overlaps.argmax(dim=1)

        # 5. 将获胜 GT 转换为布尔掩码
        is_max_overlaps = torch.zeros_like(mask_pos)
        is_max_overlaps.scatter_(dim=1, index=max_overlaps_idx.unsqueeze(1), value=True)

        # 6. 只替换发生冲突的锚点
        mask_pos = torch.where(mask_multi_gts, is_max_overlaps, mask_pos)

        # 7. 重新统计每个锚点被选中的次数
        assigned_count = mask_pos.sum(dim=1)

    # 8. 获取每个锚点对应的 GT 编号
    target_gt_idx = mask_pos.long().argmax(dim=1)

    # 9. 判断哪些锚点属于正样本
    fg_mask = assigned_count > 0

    return target_gt_idx, fg_mask, mask_pos
```

按照惯例，解释一下 `select_highest_overlaps` 的代码。

#### 1. 统计每个锚点被选中的次数

回顾上一节得到的 `mask_pos`，它的形状为 `(B, G, A)`，可以把它看成一张表：每一行代表一个 GT，每一列代表一个锚点。`True` 表示该 GT 选中了这个锚点，`False` 表示没有选中。Pytorch库的 `sum` 方法在计算时，`True` 和 `False` 会自动转换为 `1` 和 `0`，为了方便观察，下面的示意表格使用 `1` 和 `0` 分别表示 `True` 和 `False`。

例如，一张图片有 2 个 GT、5 个锚点，初选结果 `mask_pos` 如下：

```
                A0  A1  A2  A3  A4
GT0              1   1   0   0   0
GT1              0   1   1   0   0
```

可以看到：

-   A0 只被 GT0 选中；
-   A1 同时被 GT0 和 GT1 选中；
-   A2 只被 GT1 选中；
-   A3、A4 没有被任何 GT 选中。

现在，我们统计每一列中有多少个 1，就是每个锚点被选中的次数。在 PyTorch 中，只需要沿着 GT 对应的维度求和: `mask_pos.sum(dim=1)`，就可以知道一个锚点被多少GT选中。

这里的 `dim` 参数表示沿哪个维度求和，`mask_pos` 的三个维度分别是 B、G、A，其中第 1 维对应 GT，所以设置 `dim=1`，沿着这一维求和，就能统计每个锚点被多少个 GT 选中。

求和后，客户以得到：

```
assigned_count = [1, 2, 1, 0, 0]
```

`assigned_count` 的形状是 `(B, A)`。

其中：`assigned_count` 中的 `0` 表示没有被任何 GT 选中，属于背景位置；`1` 表示只被一个 GT 选中，不存在冲突；大于 `1` 表示被多个 GT 同时选中，发生了分配冲突。

因此，只需要判断 `assigned_count` 是否大于 1，就能找出所有发生冲突的锚点。

###### 2、判断是否存在冲突

我们通过 `(assigned_count > 1).any()` 来判断整个 Batch 中是否存在冲突。

这里的 `assigned_count > 1` 会得到一个布尔张量，只有被多个 GT 同时选中的锚点才为 `True`。而 `.any()` 用来判断这个张量中是否至少存在一个 `True`。如果存在冲突，就进入后面的裁决过程；如果不存在冲突，就没有必要执行后面的操作，直接进入最终结果的生成阶段。

注意，这个判断针对整个 Batch。即使只有一张图片中的一个锚点发生冲突，也会进入裁决代码。不过，后续还会通过掩码，只修改真正发生冲突的锚点，不会影响其他图片和锚点。

###### 3、标记冲突锚点

标记冲突锚点的代码是：

```python
mask_multi_gts = (assigned_count > 1).unsqueeze(1).expand(-1, n_max_boxes, -1)
```

前面已经知道，`assigned_count` 的形状为 `(B, A)`，它记录每个锚点被选中的次数。通过 `assigned_count > 1`，可以得到一个记录冲突位置的布尔掩码。

例如：`assigned_count = [[1, 2, 1, 0, 0]]`，执行 `assigned_count > 1` 后，得到的结果是：

```text
[[False, True, False, False, False]]

```

可以看到，结果掩码 `A1` 位置的值是 `True` ，表示这个位置发生了冲突。但是，这个掩码只有两个维度 `(B,A)`，而我们后面需要对原来的 `mask_pos` 进行操作。`mask_pos` 有三个维度 `(B,G,A)`，因此还需要将冲突标记扩展到 GT 维度。

首先使用 `unsqueeze(1)` 在指定位置增加一个维度，参数 `1` 表示在第2个位置增加一个维度。原来的形状为 `(B,A)`，增加第 1 维后变成 `(B,1,A)`，接下来使用 `expand()`扩展维度。

```python
.expand(-1, n_max_boxes, -1)
```

`expand` 的参数`-1` 表示保留该维度原来的大小，`n_max_boxes` 表示将中间的 GT 维度扩展到 G。

假设 G=2，最终得到：

```text
mask_multi_gts = [
    [
        [False, True, False, False, False],
        [False, True, False, False, False]
    ]
]
```

为什么要将冲突标记扩展到所有 GT 行？

因为发生冲突时，我们需要重新确定这个锚点的归属关系。例如，A1 原来同时属于 GT0 和 GT1，现在需要保留其中一个 GT，同时清除另一个 GT。因此，必须同时处理 A1 对应的所有 GT 行。

###### 4、冲突处理

现在已经知道哪些锚点发生了冲突，接下来需要找到每个锚点应该归属于哪个 GT。我们通过定位质量来判断锚点应该归属于哪个GT，注意，这里使用的是定位质量 `overlaps`，而不是对齐度量。

总体思路是：**先找到每个锚点定位质量最高的GT，然后根据是否存在冲突，决定是保持原样不变，还是更新“锚点-GT”的对应关系**。如果不存在冲突，那么就保持原样不变，如果存在冲突，那就按照锚点定位质量最高的GT，来更新掩码。

###### （1）找到每个锚点定位质量最高的GT

通过 `overlaps.argmax(dim=1)`，我们能够获得最大数值所在的位置索引，注意，我们这里需要的不是最大定位质量本身，而是**最大定位质量 GT 对应的编号**， `argmax()`方法的功能是返回最大数值所在的位置索引，正好适配这个需求。 `dim=1`表示沿 GT 维度计算。

假设有 3 个 GT、5 个锚点，对应的 `overlaps` 如下：

```text
                A0    A1    A2    A3    A4
GT0             0.70  0.50  0.20  0.10  0.30
GT1             0.40  0.80  0.60  0.20  0.10
GT2             0.30  0.60  0.90  0.30  0.20
```

执行`overlaps.argmax(dim=1)` ，沿着 GT 维度寻找每一列的最大值所在位置，得到：

```text
max_overlaps_idx = [0, 1, 2, 2, 0]
```

`max_overlaps_idx` 的具体含义是：

-   A0：GT0 的定位质量最高，编号为 0；
-   A1：GT1 的定位质量最高，编号为 1；
-   A2：GT2 的定位质量最高，编号为 2；
-   A3：GT2 的定位质量最高，编号为 2；
-   A4：GT0 的定位质量最高，编号为 0。

这里的 `max_overlaps_idx` 形状为 `(B,A)`，记录每个锚点对应的最高定位质量 GT 的编号。因为我们最终要处理的是 `mask_pos`，他的形状是 `(B,G,A)`，因此需要将 `max_overlaps_idx` 转换成一个与 `mask_pos` 形状相同的布尔掩码。

怎么转换呢？

还是使用我们之前常用方法，先创建一个和 `mask_pos` 形状相同的全零张量，然后在指定的位置上填 `1`，之前我们已经多次使用类似的方法来构建张量了。

先创建一个全零张量：`is_max_overlaps = torch.zeros_like(mask_pos)`，接下来，使用 `scatter_()` 将每个锚点对应的最高定位质量 GT 位置标记为 `1`：

```python
is_max_overlaps.scatter_(dim=1, index=max_overlaps_idx.unsqueeze(1), value=True)
```

`scatter_()`方法是 **根据给定的索引，将指定的数值写入目标张量的对应位置**。之前已经说过了，这里就不再详细解释了。

为什么要使用 `unsqueeze(1)`呢？因为原来的 `max_overlaps_idx` 形状为 `(B,A)`，而这里需要沿 GT 维度写入，所以先增加一个维度，使其变为 `(B,1,A)`。这里数值没有变化，但增加了一个维度，使索引张量能够与三维目标张量对应。

执行 `scatter_()` 后，每一列只有一个 `True`，表示该锚点对应的最高定位质量 GT。

###### （2）更新冲突锚点的掩码值

现在，我们已经有了两个掩码：

-   `mask_pos`：原来的初选正样本掩码；
-   `is_max_overlaps`：每个锚点对应最高定位质量 GT 的掩码。

现在，要做的是更新发生冲突的列，具体的代码是：

```python
mask_pos = torch.where(mask_multi_gts, is_max_overlaps, mask_pos)
```

这里使用了 PyTorch 的 `where()` 方法，它可以理解为逐元素进行条件判断：

-   条件为 `True`，选择第二个参数；
-   条件为 `False`，选择第三个参数。

因此，这行代码的意思是：

-   如果当前锚点发生冲突，就采用 `is_max_overlaps` 中的结果；
-   如果当前锚点没有发生冲突，就保留原来的 `mask_pos`。

结合前面的例子，原始 `mask_pos` 是：

```text
                A0  A1  A2  A3  A4
GT0              1   1   0   0   0
GT1              0   1   1   0   0
GT2              0   0   0   0   0
```

`A1` 同时被 `GT0` 和 `GT1` 选中，发生了冲突，假设 `A1` 的最高定位质量来自 `GT1`。

那么更新之后，最终 `mask_pos` 就是：

```text
                A0  A1  A2  A3  A4
GT0              1   0   0   0   0
GT1              0   1   1   0   0
GT2              0   0   0   0   0
```

这样就完成了冲突裁决，原来一个锚点可能被多个 GT 选中的情况已经消除。

但还没有完，前面的 `assigned_count` 记录的是裁决之前的选中次数，经过冲突处理后，原来的统计结果已经失效，我们需要重新统计每个锚点被选中的次数，更新 `assigned_count`。所有就有了再一次的调用`mask_pos.sum(dim=1)` 来给 `assigned_count` 赋值。

###### 5、提取每个锚点对应的 GT 编号

当前的 `mask_pos` 是一个三维掩码，记录每个 GT 与每个锚点之间的归属关系。

为了方便后续根据锚点找到对应的 GT 标签、GT 边界框等信息，需要进一步将三维掩码转换为二维的 GT 编号表，也就是一个记录每个锚点对应的GT编号的张量，可以想见，这个张量的形状应该是 `(B,A)`。

如果诸位还记得我们之前用过的 `argmax` 方法，应该很容易想到，要实现这个转换，`argmax` 方法正合适。

于是就有了代码：

```python
target_gt_idx = mask_pos.long().argmax(dim=1)
```

这里包含两个操作。首先，调用 `.long()`，将布尔类型转换为整数类型：`True` 转换为 1；`False` 转换为 0。

为什么要转换呢？因为这里要使用 `argmax()` 沿 GT 维度寻找最大值所在的位置，而为了避免对布尔张量直接执行 `argmax()` 的类型兼容问题，先转换为整数类型更加稳妥。

有的读者可能会疑惑，刚刚我们使用 `sum` 方法求和的时候，说 `True` 会自动转换为 `1`，`False` 会自动转换为0，怎么现在不能自动转换了吗？现在确实不能自动转换，`Pytorch` 的 `sum` 方法支持布尔类型的量到 `1`和 `0` 的自动转换，但是`argmax()`方法不会，所有我们要显式的调用一下 `long()` 方法。

接下来，使用 `argmax(dim=1)`，沿着 GT 维度寻找每个锚点对应的最大值位置。由于经过冲突裁决后，每个正样本锚点最多只有一个 `True`，所以：

-   如果某个锚点对应的 GT 行中，GT0 的位置为 1，那么返回 0；
-   如果 GT1 的位置为 1，那么返回 1；
-   如果 GT2 的位置为 1，那么返回 2。

例如 `mask_pos` 的值如下所示：

```text
                A0  A1  A2  A3  A4
GT0              1   0   0   0   0
GT1              0   1   1   0   0
GT2              0   0   0   0   0
```

沿着 GT 维度执行 `argmax()` 后，`target_gt_idx = [0, 1, 1, 0, 0]`，`target_gt_idx` 形状为 `(B,A)`，记录每个锚点对应的 GT 行编号，也就是  GT 索引。后续可以利用这个索引，从 `gt_labels` 和 `gt_bboxes` 中提取对应目标的类别和边界框。

###### 6、生成前景掩码 fg_mask

最后，还需要生成一个简单的前景掩码，用来记录一个锚点是否被选中，选中的就是前景，没有选中的就是背景。怎么判断呢？很简单，从更新后的 `assigned_count` 张量看这个锚点的计数就可以了，只要某个锚点被一个 GT 选中，其对应的计数就是 1；没有被选中的背景锚点，计数就是 0，具体代码就是：

```python
fg_mask = assigned_count > 0
```

`fg_mask` 的形状为 `(B,A)`，其中：

-   `True`：这个锚点是正样本；
-   `False`：这个锚点是背景。

至此，我们就得到了两个重要结果：

-   `target_gt_idx`：每个锚点对应哪个 GT；
-   `fg_mask`：哪些锚点属于正样本。

`select_highest_overlaps`方法的最终返回为：

| 返回值             | 形状        | 含义               |
| --------------- | --------- | ---------------- |
| `target_gt_idx` | `(B,A)`   | 每个锚点对应的 GT 编号    |
| `fg_mask`       | `(B,A)`   | 是否为正样本           |
| `mask_pos`      | `(B,G,A)` | 冲突裁决后的 GT—锚点归属掩码

---

至此，冲突裁决就完成了。

现在，每个正样本锚点最多只归属于一个 GT，每个GT也都有了它对应的锚点，但要能够判别模型预测的好不好（通过损失函数），我们还要再向前走一步。毕竟，光知道GT的编号，是没有办法计算预测损失的。

敬请期待下一节。

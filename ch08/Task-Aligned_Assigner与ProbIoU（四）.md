
## 8.5 生成训练目标—— 提取目标类别和边界框

[上一节](https://juejin.cn/editor/drafts/7699704049009229858)完成了冲突裁决。现在，每个正样本锚点最多只归属于一个 GT，并且已经通过 `target_gt_idx` 记录了它对应的 GT 编号。

但我们后续判断模型预测的准不准（通过损失函数）不能只知道一个编号，还需要知道这个 GT 的具体信息。例如，某个锚点归属于 GT1，那么它的目标类别就应该对应 GT1 的类别，目标边界框也应该对应 GT1 的坐标。

此外，模型的分类输出形状为 `(B, A, nc)`，表示每张图片有 A 个锚点，每个锚点都预测 nc 个类别的分数。我们也需要构造一份形状相同的分类目标：正样本在所属类别的位置为 1，其他类别位置为 0；背景锚点的所有类别目标都为 0。

>这种只有一个类别位置为 1、其他位置为 0 的表示方式，称为 **one-hot（独热编码）**。后面还会根据预测质量，把这个 1 调整为一个 0～1 之间的分数。

经过之前的工作，现在我们手上已经有两个数据了：

- `target_gt_idx`：形状为 `(B, A)`，记录每个锚点对应的 GT 编号；
- `fg_mask`：形状为 `(B, A)`，记录每个锚点是否为正样本。

注意：这里的 GT 编号是**每张图片内部的局部编号**。例如，某张图片有 3 个 GT，那么编号就是 0、1、2。不同图片可以拥有相同的 GT 编号，因为它们属于不同图片。

接下来需要根据这些编号，从 `gt_labels` 和 `gt_bboxes` 中提取对应的类别和边界框。

常规的思路有两种，一种是逐张图片提取；另一种是先把整个 Batch 中的 GT 按图片顺序“展平”成一个长表，再通过统一的索引一次性提取。我们采用第二种方式，代码更简洁，也便于批量处理。

假设 `B=2、G=3`，每张图片都补齐到 3 个 GT。展平前，每张图片的 GT 编号都是从 0 开始：

```text
图片 0：GT0、GT1、GT2
图片 1：GT0、GT1、GT2
```

展平后，GT 按照图片顺序排列：

```text
展平位置：     0          1         2         3           4         5
对应内容： 图片0 GT0  图片0 GT1  图片 0GT2  图片 1GT0  图片1 GT1  图片1 GT2
```

图片 0 的 GT1 在表中的位置是 1；图片 1 的 GT2 在表中的位置是 5。可以发现，图片 1 的 GT2 原本编号为 2，展平后变成了位置 5。两者之间相差 3，这个差值正好是每张图片补齐后的 GT 数量 G。

所以，只要给每张图片内部的 GT 编号加上对应的图片偏移量，就能得到展平后的索引。对于第 b 张图片，这个偏移量就是 `b * G`。

理解了这个基础，整个目标信息的提取过程可以通过4步来完成：

1. 计算展平后的 GT 索引；
2. 根据索引提取目标类别和边界框；
3. 根据类别编号构造 one-hot 分类目标；
4. 利用前景掩码，将背景锚点的分类目标全部清零。

我们先写具体的实现代码， 在 `TaskAlignedAssigner` 类中加入 `get_targets()`方法：

```python
def get_targets(self, gt_labels, gt_bboxes, target_gt_idx, fg_mask):
    """
    根据 GT 归属，提取每个锚点的类别、目标框和初始分类目标。

    输入:
        gt_labels:     (B, G, 1)，GT 类别编号，包含填充位置
        gt_bboxes:     (B, G, D)，GT 边界框，本篇 D=4
        target_gt_idx: (B, A)，每个锚点对应的 GT 编号
        fg_mask:       (B, A)，是否为正样本

    返回:
        target_labels: (B, A)，每个锚点对应的目标类别
        target_bboxes: (B, A, D)，每个锚点对应的目标边界框
        target_scores: (B, A, nc)，初始 one-hot 分类目标
    """

    # 1. 为每张图片生成编号，并增加一个维度
    batch_ind = torch.arange(self.bs, dtype=torch.long, device=gt_labels.device).unsqueeze(1)  # (B, 1)

    # 2. 将图片内的 GT 编号转换为展平后的 GT 索引
    flat_gt_idx = target_gt_idx + batch_ind * self.n_max_boxes

    # 3. 根据展平索引提取类别和边界框
    target_labels = gt_labels.long().flatten()[flat_gt_idx]
    target_bboxes = gt_bboxes.reshape(-1, gt_bboxes.shape[-1])[flat_gt_idx]

    # 4. 创建初始分类目标，并在对应类别位置写入 1
    target_scores = torch.zeros(
        (*target_labels.shape, self.num_classes),
        dtype=gt_bboxes.dtype,
        device=gt_labels.device
    )
    target_scores.scatter_(dim=2, index=target_labels.unsqueeze(-1), value=1.0)

    # 5. 将背景锚点的所有类别目标清零
    target_scores = torch.where(fg_mask.bool().unsqueeze(-1), target_scores, 0.0)

    return target_labels, target_bboxes, target_scores
```

按照代码的执行顺序，详细说明一下`get_targets()`方法的实现。

###### 1、计算展平后的 GT 索引

计算展平后的 GT 索引，使用了 PyTorch 的 `torch.arange()`方法，生成从 0 到 `self.bs-1` 的整数序列，然后通过 `unsqueeze(1)`增加一个维度，其中 `self.bs` 表示当前 Batch 中的图片数量。

例如，当前 Batch 有两张图片，那么 `torch.arange(self.bs)` 得到 `[0, 1]`，调用 `unsqueeze(1)`，在第 1 维增加一个维度，原来的形状 `(B,)` 变成 `(B, 1)`：

```python
batch_ind = [
    [0],
    [1]]
```

为什么要增加这个维度？因为后面要将图片偏移量与 `target_gt_idx` 相加。`target_gt_idx` 的形状是 `(B, A)`，而 `batch_ind` 的形状是 `(B, 1)`。两个张量相加时，PyTorch 会利用广播机制，把每张图片的偏移量应用到该图片的全部锚点。

接下来计算展平后的索引，方法就是我们之前讲的图片索引计算方法，`self.n_max_boxes` 表示每张图片补齐后的 GT 数量，也就是 G。`batch_ind * self.n_max_boxes` 就是每张图片的偏移量。`flat_gt_idx = target_gt_idx + batch_ind * self.n_max_boxes`，每个锚点对应的局部 GT 编号就转换成了整个展平 GT 表中的索引。

###### 2、根据索引提取类别和边界框

有了展平后的索引，接下来就可以从 GT 数据中提取对应的类别和边界框。

###### （1）提取类别

类别提取代码 `target_labels = gt_labels.long().flatten()[flat_gt_idx]` 包含三个操作。
首先，`gt_labels.long()` 将类别编号转换为 `PyTorch` 中常用的长整型，因为后面要把类别编号作为 `scatter_()` 的索引，而索引需要使用整数类型。这样也能避免输入的 `gt_labels` 使用其他整数类型时出现索引类型不匹配的问题。
接着，`flatten()` 将原来的 GT 类别张量展平成一维。原来 `gt_labels` 的形状是 `(B, G, 1)`，展平后变成长度为 `B*G` 的一维张量。

例如，原来的类别编号为：

```python
gt_labels = [
    [[0], [2], [1]],
    [[1], [0], [2]]
]
```

展平后变成：`[0, 2, 1, 1, 0, 2]`。

最后，使用 `[flat_gt_idx]` 按照索引提取类别。由于 `flat_gt_idx` 的形状为 `(B, A)`，提取后的 `target_labels` 也具有相同的形状 `(B, A)`。

###### （2）提取边界框

提取边界框的代码 `target_bboxes = gt_bboxes.reshape(-1, gt_bboxes.shape[-1])[flat_gt_idx]` 使用 `reshape()` 将 `gt_bboxes` 的图片维和 GT 维合并。

`gt_bboxes` 原来的形状是 `(B, G, 4)`，其中 4 表示一个边界框包含的坐标数量，调整后变成 `(B*G, 4)`，每一行仍然完整保存一个 GT 的四个坐标。

`reshape`方法中的参数 `-1` 表示让 PyTorch 根据其他维度自动计算这一维的大小；`gt_bboxes.shape[-1]` 则表示保留最后一个维度，也就是边界框的坐标维度。随后，同样使用 `flat_gt_idx` 提取对应的边界框，得到形状为 `(B, A, 4)` 的 `target_bboxes`。

为什么类别和边界框可以使用同一个索引？因为 `gt_labels` 和 `gt_bboxes` 都按照相同的图片顺序和 GT 顺序存储。展平后，它们仍然保持一一对应，所以使用相同的 `flat_gt_idx` 就能提取出同一个 GT 的类别和边界框。

到这里，我们已经得到了每个锚点对应的目标类别 `target_labels` 和目标边界框 `target_bboxes`。

###### 3、根据类别编号构造 one-hot 分类目标

模型的分类输出形状为 `(B, A, nc)`。因此，目标分类张量也需要具有相同的形状。

我们还是先创建一个全零张量：

```python
target_scores = torch.zeros(
    (*target_labels.shape, self.num_classes),
    dtype=gt_bboxes.dtype,
    device=gt_labels.device
)
```

这里的 `target_labels.shape` 是 `(B, A)`，`self.num_classes` 是类别总数 nc，所以创建出来的 `target_scores` 形状为 `(B, A, nc)`。

使用 `gt_bboxes.dtype`，是因为分类目标后面还要参与浮点数运算，因此需要使用浮点类型，这里沿用边界框的数据类型，确保目标张量能够参与后续计算。

接下来，需要根据 `target_labels`，在每个锚点对应的类别位置写入 1，这又是 `scatter` 方法的功能：

```python
target_scores.scatter_(dim=2, index=target_labels.unsqueeze(-1), value=1.0)
```

`dim=2` 表示沿着第 2 维，也就是类别维写入。`index=target_labels.unsqueeze(-1)`用来表示写入位置， `target_labels` 形状是 `(B, A)`，每个位置保存一个类别编号，调用 `unsqueeze(-1)` 后，在最后增加一个维度，形状变成 `(B, A, 1)`。 `value=1.0` 表示 `scatter_()` 会在类别维度上将 `index` 索引指定位置的值设置为 1.0。

假设类别总数 `nc=3`，某个正样本的目标类别为 2，那么它对应的 one-hot 分类目标就是 `[0, 0, 1]`。如果三个锚点的目标类别分别为 0、2、1，那么初始分类目标为：

```text
锚点 A0：[1, 0, 0]
锚点 A1：[0, 0, 1]
锚点 A2：[0, 1, 0]
```

这里需要注意，`scatter_()` 只是根据类别编号写入对应位置，并不知道锚点是不是正样本。因此，即使某个锚点是背景，也会暂时按照 `target_labels` 写入一个 `1`。

下一步需要利用 `fg_mask`，将背景锚点的分类目标全部清零。

###### 4、将背景锚点分类目标清零

将背景锚点分类目标清零的代码使用了 `torch.where()`方法，如前文介绍的一样，它会根据条件逐元素选择结果：条件为 `True` 时保留第二个参数，条件为 `False` 时使用第三个参数。

```python
target_scores = torch.where(fg_mask.bool().unsqueeze(-1), target_scores, 0.0)
```

`fg_mask` 的形状为 `(B, A)`，记录每个锚点是否为正样本。调用 `unsqueeze(-1)` 后，形状变成 `(B, A, 1)`，`target_scores` 的形状是 `(B, A, nc)`。由于最后一个维度的大小为 1，PyTorch 会利用广播机制，将每个锚点的前景标志应用到该锚点的全部 nc 个类别位置。

因此：

- 正样本的 `fg_mask` 为 `True`，保留刚才生成的 one-hot 分类目标；
- 背景锚点的 `fg_mask` 为 `False`，所有类别位置都被设置为 0。

假设 `nc=3`，三个锚点的初始分类目标分别为 `[1,0,0]`、`[0,0,1]`、`[0,1,0]`，而 `fg_mask` 为 `[True, False, True]`，处理后得到：

```text
A0：[1, 0, 0]
A1：[0, 0, 0]
A2：[0, 1, 0]
```

这样，背景锚点就不会被当作任何类别的正样本。

最后，`get_targets()` 返回三个张量：`target_labels` 的形状为 `(B,A)`，`target_bboxes` 的形状为 `(B,A,D)`，`target_scores` 的形状为 `(B,A,nc)`。

---

## 8.6 目标分数—— 给正样本加上质量差异

上一节已经生成了 one-hot 分类目标。对于正样本来说，所属类别位置的目标值为 `1`，其他类别位置为 `0`。但这里还有一个问题：**同样是正样本，不同锚点的预测质量可能差别很大。**

例如，两个锚点都负责同一个 GT。一个锚点的预测框与 GT 非常接近，另一个锚点虽然通过了 Top-k 筛选，但定位效果并不理想。如果它们所属类别的目标值都固定为 1，就无法体现这种质量差异。

看到这里，也许有人会疑惑，通过分类预测的值，来体现定位质量？这不是两个事情吗？为什么要这么做？

这是因为，在目标检测的推理阶段，分类分数不仅用于判断目标类别，还经常用于筛选和排序候选框。如果分类分数只反映类别判断，而不反映定位质量，就可能出现分类分数很高、但预测框定位效果较差的情况。

因此，TAL 希望让分类分支在学习目标类别的同时，也能够感知预测框的定位质量。

既然前面已经计算了对齐度量和定位质量，因此我们可以继续利用这些信息。具体做法是：保留原来的类别归属，根据每个正样本的对齐度量和定位质量，将目标类别位置原来的 1 调整为一个 0～1 之间的分数。这个分数称为**软分类目标**。

这样，定位质量较好的正样本获得较高的目标分数，定位质量较差的正样本获得较低的目标分数。**分类目标不再只是告诉模型目标是什么，还进一步告诉模型当前预测结果的质量如何。**

这种同时考虑分类与定位质量的监督方式，有助于使分类分数与定位质量保持一致，从而让模型在推理阶段更合理地筛选和排序检测结果。

###### 1、计算软分类目标

那这个`1` 要怎么转换成一个 0～1 之间的分数呢？刚刚说了，继续利用对齐度量和定位质量，那能不能直接使用对齐度量呢？

直接使用对齐度量不是一个好的选择，因为前面计算对齐度量时，使用的公式是 `t = s^α × u^β`，其中 `α=0.5、β=6`。由于定位质量要经过六次幂，计算得到的对齐度量可能比较小。例如，当 `s=0.5、u=0.5` 时，`t≈0.01105`。

如果直接将原始对齐度量填入分类目标，数值会受到幂次运算的影响，并不适宜直接作为用于分类监督的质量分数。

TAL 采用了逐 GT 归一化的方法：首先，将每个正样本的对齐度量除以当前 GT 对应的最大对齐度量，得到它相对于该 GT 最佳候选的对齐程度；然后，再乘以该 GT 所有正样本中的最大定位质量。这样处理有两个作用：

-   在同一个 GT 内部，保留不同正样本之间的相对对齐程度；
-   在不同 GT 之间，保留各自的定位质量水平。

具体来说，对于某个 GT，设它的最大对齐度量为 `t_max`，最大定位质量为 `u_max`，那么某个正样本的软分类目标为：

`q = t × u_max / (t_max + eps)`

这里的 `eps` 是一个很小的数，用于避免分母为 0。

这个公式可以分成两部分理解：

- `t / (t_max + eps)`：表示当前正样本的对齐度量相对于该 GT 最佳候选的比例；
- `u_max`：表示该 GT 最佳候选所达到的定位质量水平。

因此，同一个 GT 内，对齐度量越高的正样本，通常得到的目标分数越高；而如果这个 GT 的预测框整体定位质量不高，即使是它最好的候选，目标分数也不会被直接抬高到 1。

需要注意，`t_max` 和 `u_max` 分别取最大值，不要求它们来自同一个锚点。

为了方便理解，我们用一个例子来详细说明软分类目标的计算。

假设某个 GT 最终保留了三个正样本（3个锚点），它们的对齐度量和定位质量如下：

| 正样本 | 对齐度量 t | 定位质量 u | 目标分数 q（忽略很小的 eps） |
| --- | ---: | ---: | ---: |
| A | 0.20 | 0.80 | `0.20 / 0.20 × 0.80 = 0.80` |
| B | 0.10 | 0.70 | `0.10 / 0.20 × 0.80 = 0.40` |
| C | 0.04 | 0.60 | `0.04 / 0.20 × 0.80 = 0.16` |

这里 `t_max=0.20`，`u_max=0.80`。

三个锚点仍然都负责同一个类别，但该类别对应的目标值分别为 0.80、0.40 和 0.16。

可以看到，A 的对齐度量最高，因此目标分数最高；C 的对齐度量较低，因此目标分数也较低。同时，最高目标分数为 0.80，而不是 1.0，保留了这个 GT 当前能够达到的定位质量水平。

需要注意的是，这个归一化是针对每个 GT 分别进行的。不同 GT 的归一化基准可能不同，因此跨 GT 比较时，不能只看原始对齐度量 t，就判断最终软分类目标 q 的大小。

###### 2、软分类目标的代码实现

软分类目标的代码实现时，需要利用`mask_pos` 掩码，清除不再属于当前 GT 的对齐度量和定位质量，再按照前面的公式计算软分类目标值。

先写出核心代码，注意，这只是计算的核心代码，不是完整的方法，我们先把核心代码讲清楚，后续再给出完整的方法：

```python
# 1. 只保留最终归属于当前 GT 的对齐度量
align_metric = align_metric * mask_pos

# 2. 对每个 GT，分别取得最大对齐度量和最大定位质量
pos_align_metrics = align_metric.amax(dim=-1, keepdim=True)
pos_overlaps = (overlaps * mask_pos).amax(dim=-1, keepdim=True)

# 3. 计算每个 GT—锚点配对的软分类目标分数
pair_scores = align_metric * pos_overlaps / (
    pos_align_metrics + self.eps
)

# 4. 沿 GT 维度提取每个锚点对应的目标分数
norm_align_metric = pair_scores.amax(dim=1).unsqueeze(-1)

# 5. 将目标分数乘到 one-hot 分类目标上
target_scores = target_scores * norm_align_metric
```

解释一下这几行代码。

###### （1）只保留最终归属关系对应的对齐度量

`align_metric` 的形状为 `(B,G,A)`，记录每个 GT 与各个锚点之间的对齐度量。经过冲突裁决后的 `mask_pos` 也具有相同的形状。执行 `align_metric * mask_pos` 时，布尔掩码中的 `True` 会保留原来的评分，`False` 会将对应位置变成 0。这样，每个锚点只在最终归属的 GT 所在行保留有效评分，其他 GT 行对应的评分全部清零。

这里利用的是浮点张量与布尔张量相乘的规则，不需要提前把 `mask_pos` 转换成整数类型。

###### （2）分别计算每个 GT 的最大对齐度量和最大定位质量

`pos_align_metrics = align_metric.amax(dim=-1, keepdim=True)` 沿最后一个维度，也就是锚点维 A，取每个 GT 对应的最大对齐度量。

这里使用 `amax()`方法获取我们需要的是最大数值。参数 `keepdim=True` 表示保留被计算的维度，只是将它的长度变为 1。因此，结果形状为 `(B,G,1)`。

同样，`pos_overlaps = (overlaps * mask_pos).amax(dim=-1, keepdim=True)` 先通过 `mask_pos` 排除没有最终归属关系的配对，再沿锚点维度取每个 GT 的最大定位质量，结果形状同样为 `(B,G,1)`。

为什么要保留最后这一维？这是因为后面需要把每个 GT 的最大值应用到该 GT 对应的全部锚点。保留长度为 1 的维度，可以让 PyTorch 利用广播机制完成计算。

###### （3）计算每个 GT—锚点配对的软分类目标

根据前面软分类目标的计算公式，执行：

`pair_scores = align_metric * pos_overlaps / (pos_align_metrics + self.eps)`。

此时，`align_metric` 的形状为 `(B,G,A)`，而 `pos_overlaps` 和 `pos_align_metrics` 的形状均为 `(B,G,1)`。由于最后一个维度的大小为 1，PyTorch 会将每个 GT 对应的两个最大值应用到该行的所有锚点，最终得到形状为 `(B,G,A)` 的 `pair_scores`。

其中，只有最终归属于当前 GT 的锚点才可能得到非零分数。如果某个 GT 没有留下正样本，或者它的所有对齐度量都为 0，那么分子也为 0。分母中的 `eps` 用于避免除零，最终得到的分数仍然为 0。

### （4）从 GT 维度提取每个锚点的目标分数

现在，`pair_scores` 仍然是 `(B,G,A)`，一个锚点对应 G 个 GT 位置。经过冲突裁决后，每个锚点最多只归属于一个 GT。因此，沿着 GT 维度取最大值，就能得到每个锚点唯一的目标分数：

`norm_align_metric = pair_scores.amax(dim=1).unsqueeze(-1)`。

这里的 `amax(dim=1)` 返回最大数值，结果形状为 `(B,A)`；随后调用 `unsqueeze(-1)`，增加一个最后维度，得到 `(B,A,1)`。

背景锚点没有归属关系，对应的所有配对分数都是 0，因此最终目标分数也为 0。

###### （5）将质量分数写入分类目标

最后执行 `target_scores = target_scores * norm_align_metric`。此时，`target_scores` 的形状为 `(B,A,nc)`，`norm_align_metric` 的形状为 `(B,A,1)`。通过广播，每个锚点的目标分数会乘到该锚点的全部类别位置上。由于 one-hot 分类目标只有所属类别的位置为 1，因此最终只有目标类别位置保留质量分数，其他类别仍然为 0。

这样，初始 one-hot 分类目标就变成了软分类目标。

---

## 8.7 完整入口——一次分配的完整组装

到这里，样本分配所需的主要方法都已经实现：

- `get_pos_mask()`：串联几何粗筛、对齐度量计算和 Top-k 初选；
- `select_highest_overlaps()`：解决多个 GT 同时选中同一个锚点的冲突；
- `get_targets()`：根据最终 GT 归属提取类别和边界框，并构造初始分类目标。

最后，需要编写一个统一的入口，将这些步骤按照正确的顺序组织起来，并完成软分类目标的计算。

还有一种特殊情况需要提前处理：如果整个 Batch 都没有 GT，那么 GT 维度 G 就是 0。此时没有目标可以进行最大值计算，也无法根据 GT 编号提取类别和边界框。因此，需要直接返回全背景结果。

在 `TaskAlignedAssigner` 类中加入 `forward()` 方法：

```python
@torch.no_grad()
def forward(self, pd_scores, pd_bboxes, anc_points,
            gt_labels, gt_bboxes, mask_gt):
    """
    水平框任务对齐分配器入口。

    输入:
        pd_scores:  (B, A, nc)，经过 sigmoid 的分类分数
        pd_bboxes:  (B, A, 4)，已解码的 xyxy 预测框
        anc_points: (A, 2)，锚点中心坐标
        gt_labels:  (B, G, 1)，合法类别编号，填充位置填 0
        gt_bboxes:  (B, G, 4)，xyxy 标注框，填充位置填 0
        mask_gt:    (B, G, 1)，真实 GT 为 True，填充位置为 False

    返回:
        target_labels: (B, A)，目标类别
        target_bboxes: (B, A, 4)，目标边界框
        target_scores: (B, A, nc)，软分类目标
        fg_mask:       (B, A)，正样本掩码
        target_gt_idx: (B, A)，图片内部的 GT 编号

    说明:
        预测框、GT 框和锚点必须使用相同的坐标系和单位。
        所有输入张量应位于同一设备。
        背景位置的类别、边界框和 GT 编号是占位值，
        后续使用时必须结合 fg_mask。
    """

    # 1. 记录当前 Batch 的图片数量和 GT 数量
    self.bs = pd_scores.shape[0]
    self.n_max_boxes = gt_bboxes.shape[1]

    #. 整个 Batch 没有 GT，直接返回全背景结果
    if self.n_max_boxes == 0:
        return (
            torch.full_like(
                pd_scores[..., 0], self.num_classes, dtype=torch.long
            ),
            torch.zeros_like(pd_bboxes),
            torch.zeros_like(pd_scores),
            torch.zeros_like(pd_scores[..., 0], dtype=torch.bool),
            torch.zeros_like(pd_scores[..., 0], dtype=torch.long)
        )

    # 3. 几何粗筛、对齐度量计算和 Top-k 初选
    mask_pos, align_metric, overlaps = self.get_pos_mask(
        pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt
    )

    # 4. 解决多个 GT 同时选中同一个锚点的冲突
    target_gt_idx, fg_mask, mask_pos = select_highest_overlaps(
        mask_pos, overlaps, self.n_max_boxes
    )

    # 5. 根据最终 GT 归属提取目标类别和边界框
    target_labels, target_bboxes, target_scores = self.get_targets(
        gt_labels, gt_bboxes, target_gt_idx, fg_mask
    )

    # 6. 只保留最终归属关系对应的对齐度量
    align_metric = align_metric * mask_pos

    # 7. 计算每个 GT 的最大对齐度量和最大定位质量
    pos_align_metrics = align_metric.amax(dim=-1, keepdim=True)
    pos_overlaps = (overlaps * mask_pos).amax(dim=-1, keepdim=True)

    # 8. 计算配对分数，并沿 GT 维度取得每个锚点的目标分数
    pair_scores = align_metric * pos_overlaps / (
        pos_align_metrics + self.eps
    )
    norm_align_metric = pair_scores.amax(dim=1).unsqueeze(-1)

    # 9. 将质量分数调整到初始分类目标中
    target_scores = target_scores * norm_align_metric

    return target_labels, target_bboxes, target_scores, fg_mask, target_gt_idx
```

来捋一下 `forward` 方法的执行顺序。

###### （1）记录当前 Batch 的尺寸

首先，`self.bs = pd_scores.shape[0]` 获取当前 Batch 的图片数量；`self.n_max_boxes = gt_bboxes.shape[1]` 获取每张图片补齐后的 GT 数量。

为什么不在创建分配器对象时就固定这两个值？因为不同 Batch 中的图片数量以及 GT 数量可能不同。这两个值应该根据当前输入动态确定，不能在初始化时写死。前面的 `get_box_metrics()` 和这里的 `get_targets()` 都需要使用这些信息。

###### （2）处理整个 Batch 没有 GT 的情况

```python
if self.n_max_boxes == 0:
    return (
        torch.full_like(
            pd_scores[..., 0], self.num_classes, dtype=torch.long
        ),
        torch.zeros_like(pd_bboxes),
        torch.zeros_like(pd_scores),
        torch.zeros_like(pd_scores[..., 0], dtype=torch.bool),
        torch.zeros_like(pd_scores[..., 0], dtype=torch.long)
    )
```

如果 `G=0`，说明整个 Batch 都没有 GT。这时没有任何正样本，所有锚点都应该作为背景处理。

因此，直接创建并返回五个结果。这里的 `pd_scores[..., 0]` 表示取出分类分数张量最后一个维度中的第 0 类分数。原来的 `pd_scores` 形状为 `(B,A,nc)`，取出一个类别后，形状变成 `(B,A)`。这里主要是借用它的形状和设备，创建与锚点一一对应的结果张量。

五个返回值分别是：

| 返回值 | 创建方式 | 含义 |
| --- | --- | --- |
| `target_labels` | 全部填为 `self.num_classes` | 背景类别的占位编号 |
| `target_bboxes` | 全零 | 没有有效目标框 |
| `target_scores` | 全零 | 所有类别的分类目标均为 0 |
| `fg_mask` | 全 False | 所有锚点都是背景 |
| `target_gt_idx` | 全 0 | 占位 GT 编号 |

这里的 `self.num_classes` 不属于正常类别编号，因为合法类别编号范围是 `[0, nc-1]`。它只是一个用于表示背景的占位值。

注意，这个分支只处理整个 Batch 的 GT 维度为 0 的情况。如果 Batch 中有些图片没有目标、另一些图片有目标，那么统一填充后 G 仍然大于 0，不会进入这个分支。没有目标的图片会通过 `mask_gt` 将填充位置标记为无效，继续执行正常流程。

###### （3）生成初选正样本

```python
mask_pos, align_metric, overlaps = self.get_pos_mask(pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt)
```

调用前面实现的 `get_pos_mask()`，完成 GT 有效性判断、几何粗筛、对齐度量计算和 Top-k 选择。

返回三个张量：

- `mask_pos`：初选正样本掩码；
- `align_metric`：对齐度量；
- `overlaps`：定位质量。

###### （4）解决冲突，确定最终 GT 归属

```python
target_gt_idx, fg_mask, mask_pos = select_highest_overlaps( mask_pos, overlaps, self.n_max_boxes)
```

调用上一节实现的模块级函数 `select_highest_overlaps()`，完成冲突裁决。

返回结果也是三个张量：

- `target_gt_idx`：每个锚点最终对应的 GT 编号；
- `fg_mask`：每个锚点是否为正样本；
- `mask_pos`：冲突裁决后的 GT—锚点归属掩码。

注意，这里的 `mask_pos` 已经不是最初的初选掩码，而是冲突裁决后的最终归属关系。后续计算质量分数时，必须使用这个更新后的掩码。

###### （5）提取目标类别和边界框

```python
target_labels, target_bboxes, target_scores = self.get_targets(
    gt_labels, gt_bboxes, target_gt_idx, fg_mask)
```

根据每个锚点最终对应的 GT 编号，从原始标注中提取类别和边界框，并生成 one-hot 分类目标。

此时，正样本的所属类别位置为 1，其他类别为 0；背景锚点的所有类别目标已经清零。

###### （6）计算最终软分类目标

计算最终软分类目标的代码，就是我们在上文介绍的软分类目标的代码实现。

首先使用冲突裁决后的 `mask_pos` 清除不再属于当前 GT 的对齐度量，然后分别计算每个 GT 的最大对齐度量和最大定位质量，再计算配对分数。最后，沿 GT 维度取最大值，得到每个锚点的质量分数，并乘到 one-hot 分类目标上。经过这一过程，`target_scores` 就从最初的 0/1 分类目标变成了软分类目标。

`forward` 方法最终返回五个张量：

| 返回值 | 形状 | 含义 |
| --- | --- | --- |
| `target_labels` | `(B,A)` | 每个锚点对应的目标类别 |
| `target_bboxes` | `(B,A,4)` | 每个锚点对应的目标边界框 |
| `target_scores` | `(B,A,nc)` | 经过质量归一化的软分类目标 |
| `fg_mask` | `(B,A)` | 是否为正样本 |
| `target_gt_idx` | `(B,A)` | 每个锚点对应的 GT 编号 |

其中，`target_scores` 已经可以直接作为分类损失的目标；`target_bboxes` 则为后续边界框回归损失提供目标框。

再次提醒：背景位置的 `target_labels`、`target_bboxes` 和 `target_gt_idx` 只是占位结果，不能单独解释为有效的 GT 分配，必须结合 `fg_mask` 使用。

代码开头的 `@torch.no_grad()` 是 PyTorch 提供的装饰器，表示执行这个方法时不记录梯度，也不构建反向传播计算图。因为这里的任务是根据当前预测结果，为锚点确定正负样本、GT 归属和训练目标。Top-k 选择、冲突裁决等操作属于离散的目标分配过程，并不需要通过反向传播来调整这些分配结果。

---

## 8.8 验证——让一次冲突真正发生

代码全部实现之后，不能只根据函数能够运行就判断样本分配正确。

我们设计一个能够触发冲突的简单例子，检查 GT 选择、冲突裁决和目标分数是否符合预期。

下面使用 4 个锚点、2 个真实 GT 和 1 个填充 GT，构造一个小型验证案例。

###### 1、设计测试数据

设置两个水平框：

```text
GT0 = [0, 0, 10, 10]
GT1 = [2, 0, 12, 10]
```

两个框在水平方向存在重叠。

再设置 4 个锚点：

```text
A0 = (1, 5)
A1 = (5, 5)
A2 = (11, 5)
A3 = (15, 5)
```

根据锚点中心是否位于 GT 框内部，可以得到：

| 锚点 | GT0 | GT1 |
| --- | --- | --- |
| A0 | 框内 | 框外 |
| A1 | 框内 | 框内 |
| A2 | 框外 | 框内 |
| A3 | 框外 | 框外 |

因此，GT0 的几何候选是 A0、A1；GT1 的几何候选是 A1、A2。

将 `topk` 设置为 2，并确保这些候选具有正的对齐度量，那么：

- GT0 会初选 A0、A1；
- GT1 会初选 A1、A2。

A1 就成为两个 GT 同时选中的冲突锚点。

为了验证冲突裁决，设置 A1 的预测框恰好等于 GT1。这样，A1 与 GT1 的定位质量高于与 GT0 的定位质量，最终应该归属于 GT1。另外，A2 的预测框设置为比 GT1 略窄，用于观察软分类目标：虽然 A2 仍然归属于 GT1，但定位质量低于 A1，因此它的目标分数也应该更低。

###### 2、编写测试程序

确认 `assigner.py` 已经包含前面实现的代码。在它的同级目录中新建 `demo_tal.py`，写入以下内容：

```python
import torch

from assigner import TaskAlignedAssigner


def demo_task_aligned_assigner():
    # 4 个锚点中心
    anc_points = torch.tensor([
        [1.0, 5.0],
        [5.0, 5.0],
        [11.0, 5.0],
        [15.0, 5.0]
    ])

    # 分类分数已经经过 sigmoid，不是 logits。
    # 这里每个类别分数都设为 0.9，便于突出定位质量的影响。
    # 分类分数不要求在类别维度上的总和为 1。
    pd_scores = torch.full((1, 4, 3), 0.9)

    # 4 个锚点对应的预测框
    pd_bboxes = torch.tensor([[
        [0.0, 0.0, 10.0, 10.0],  # A0：与 GT0 重合
        [2.0, 0.0, 12.0, 10.0],  # A1：与 GT1 重合
        [3.0, 0.0, 12.0, 10.0],  # A2：比 GT1 窄一点
        [14.0, 4.0, 16.0, 6.0]   # A3：位于两个 GT 外
    ]])

    # GT0 的类别为 0，GT1 的类别为 2。
    # 第三个位置是填充 GT，类别编号填 0。
    gt_labels = torch.tensor([[
        [0],
        [2],
        [0]
    ]])

    # 两个真实 GT 和一个填充框
    gt_bboxes = torch.tensor([[
        [0.0, 0.0, 10.0, 10.0],
        [2.0, 0.0, 12.0, 10.0],
        [0.0, 0.0, 0.0, 0.0]
    ]])

    # 前两个 GT 有效，第三个是填充 GT
    mask_gt = torch.tensor([[
        [True],
        [True],
        [False]
    ]])

    # 创建任务对齐分配器
    assigner = TaskAlignedAssigner(
        topk=2,
        num_classes=3,
        alpha=0.5,
        beta=6.0
    )

    # 执行一次完整的样本分配
    (
        target_labels,
        target_bboxes,
        target_scores,
        fg_mask,
        target_gt_idx
    ) = assigner.forward(
        pd_scores,
        pd_bboxes,
        anc_points,
        gt_labels,
        gt_bboxes,
        mask_gt
    )

    # 取得正样本锚点的编号
    positive_ids = fg_mask[0].nonzero(as_tuple=True)[0]

    # 统计每个正样本的目标分数
    positive_scores = target_scores.sum(dim=-1)[0, positive_ids]

    print("正样本锚点:", positive_ids.tolist())
    print("对应 GT 编号:", target_gt_idx[0, positive_ids].tolist())
    print("对应目标类别:", target_labels[0, positive_ids].tolist())
    print(
        "目标分数:",
        [round(x, 4) for x in positive_scores.tolist()]
    )
    print("背景分类目标:", target_scores[0, 3].tolist())

    # 验证正样本及其最终 GT 归属
    assert positive_ids.tolist() == [0, 1, 2]
    assert target_gt_idx[0, positive_ids].tolist() == [0, 1, 1]
    assert target_labels[0, positive_ids].tolist() == [0, 2, 2]

    # A1、A2 最终都应该使用 GT1 的目标框
    torch.testing.assert_close(
        target_bboxes[0, 1], gt_bboxes[0, 1]
    )
    torch.testing.assert_close(
        target_bboxes[0, 2], gt_bboxes[0, 1]
    )

    # A3 是背景，所有类别目标都应该为 0
    assert target_scores[0, 3].count_nonzero().item() == 0

    # A2 的定位质量低于 A1，因此目标分数也应该更低
    assert 0 < positive_scores[2] < positive_scores[1]

    # 检查结果中不存在 NaN 或 Inf
    assert torch.isfinite(target_scores).all()

    # 再验证整个 Batch 没有 GT 的情况
    empty_result = assigner.forward(
        pd_scores,
        pd_bboxes,
        anc_points,
        torch.zeros((1, 0, 1), dtype=torch.long),
        torch.zeros((1, 0, 4)),
        torch.zeros((1, 0, 1), dtype=torch.bool)
    )

    assert not empty_result[3].any()
    assert empty_result[2].count_nonzero().item() == 0

    print("空 GT 批次正样本数:", int(empty_result[3].sum()))
    print("检查通过")


if __name__ == "__main__":
    demo_task_aligned_assigner()
```

这里需要注意，`pd_scores` 已经是经过 sigmoid 的分类分数，而不是原始 logits。各类别分数也不要求加起来等于 1，因为这里使用的是独立类别预测分数，而不是多类别互斥概率分布。

###### 3、运行并检查结果

在 `assigner.py` 和 `demo_tal.py` 所在目录执行：

```bash
python demo_tal.py
```

预期输出：

```text
正样本锚点: [0, 1, 2]
对应 GT 编号: [0, 1, 1]
对应目标类别: [0, 2, 2]
目标分数: [1.0, 1.0, 0.527]
背景分类目标: [0.0, 0.0, 0.0]
空 GT 批次正样本数: 0
检查通过
```

这里的目标分数保留四位小数。由于计算中加入了很小的 `eps`，实际数值可能略低于 1，但四舍五入后显示为 1.0。

###### 4、对照结果理解整个过程

这组测试结果可以与前面的算法步骤逐项对应：

| 锚点 | 几何筛选情况 | 初选情况 | 最终归属 | 目标类别 |
| --- | --- | --- | --- | --- |
| A0 | 位于 GT0 内 | GT0 选中 | GT0 | 0 |
| A1 | 同时位于 GT0、GT1 内 | 两个 GT 都选中 | GT1 | 2 |
| A2 | 位于 GT1 内 | GT1 选中 | GT1 | 2 |
| A3 | 位于两个 GT 外 | 没有被选中 | 背景 | 无 |

其中，A1 是这次测试最重要的部分：它最初同时被 GT0 和 GT1 选中，但因为预测框与 GT1 完全重合，最终归属于 GT1。

A2 也归属于 GT1，但它的预测框比 GT1 略窄，定位质量低于 A1。因此，A2 的软分类目标分数也低于 A1。

对于 A3，它没有通过几何筛选，属于背景，三个类别的目标值全部为 0。

最后，程序还测试了整个 Batch 没有 GT 的情况。此时分配器直接返回全背景结果，不会执行后续的 GT 索引和最大值计算。

关于 A2 的目标分数：它与 GT1 的 IoU 为 0.9，扣除 CIoU 中心距离惩罚后，定位质量约为 0.89875。由于 A1 与 GT1 完全重合，GT1 的最大定位质量为 1，因此忽略很小的 `eps` 后，A2 的软分类目标约为 `0.89875^6≈0.527`。这也验证了质量归一化确实保留了不同正样本之间的定位质量差异。

---

到这里，水平框版本的任务对齐分配器已经完成。

我们依次实现了几何粗筛、对齐度量计算、Top-k 初选、冲突裁决、目标类别和边界框提取，以及软分类目标的生成。

现在，整个过程已经能够通过 `forward()` 一次性执行。接下来，我们将把这套流程用于旋转框目标检测。

不同于水平框，旋转框还有几个难题在等着我们。

欲知如何处理，敬请期待下一节。

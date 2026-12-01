# 重塑视界 ------ OBB检测头与DFL解码（四）


## 7.6 接进 YAML

前面已经实现了 `Detect` 和 `OBB`，但它们还只是独立的模块。要让网络真正使用 `OBB` 检测头，还需要把它接入模型构建流程，并在 `YAML` 中具体指定使用哪个检测头。

### 7.6.1 修改 `parse_model` 方法

`ch07/model.py` 中的 `parse_model` 负责根据 `YAML` 逐层创建网络。现在 `YAML` 里会出现 `OBB` 这个新模块的名字，因此需要先确保模型构建代码能够导入并识别它。

打开`ch07/nn/__init__.py`文件，再次确认已经导出了新写的检测头。

打开 `ch07/model.py`，在文件顶部补充导入。原来的 `SimpleHead`暂时保留，旧配置仍可能用到它：

``` python
from nn import Conv, DWConv, Bottleneck, C2f, C3k2, SPPF, Concat, DFL

# SimpleHead 保留；Detect 和 OBB 是本卷新增的检测头
from nn import SimpleHead, Detect, OBB
```

然后，在 `parse_model` 的主循环中找到处理模块类型的 `if / elif` 代码，在 `Concat` 对应的分支后面加入：

``` python
        elif m in {Detect, OBB}:
            # 根据 YAML 中的 from，读取各个输入尺度的通道数
            args.append([ch[x] for x in f])

            # OBB 比基础 Detect 多接收一个参数 ne，表示额外预测的通道数
            if m is OBB:
                args.insert(1, 1)  # 当前每个锚点预测 1 个角度
```

这几行代码的关键，是让 `parse_model` 函数自动把输入特征图的通道数传给检测头，而不是要求我们在 YAML 中手动填写。以 YAML 中的最后一行为例：

``` yaml
- [[15, 18, 21], 1, OBB, [nc]]
```

其中，`[15, 18, 21]` 表示将第 15、18、21 层的输出作为 OBB 的输入。`[nc]` 是传给检测头的初始参数。假设 `nc=15`，三个输入尺度的通道数分别是 `64、128、256`，参数就会经历以下变化：

``` text
初始 args：
[15]

追加各尺度通道数：
[15, [64, 128, 256]]

如果模块是 OBB，在第 2 个位置插入 ne=1：
[15, 1, [64, 128, 256]]

最终相当于调用：
OBB(nc=15, ne=1, ch=[64, 128, 256])
```

这里的 `args.insert(1, 1)` 是因为 `OBB` 的初始化方法接收 `nc、ne、ch` 三个参数。 `Detect`检测头 不需要 `ne`，所以不执行这一步。

因为输入通道数**由 `parse_model` 根据 YAML 中的 `from`自动推算**。所以即便以后调整了 `Backbone` 或 `Neck` 的通道配置，只要对应的层索引和模型结构仍然正确，就不必再手动修改检测头的 `ch` 参数。

### 7.6.2 修改 `cfg/yolo-obb.yaml`

上一卷使用的配置文件是 `cfg/yolo-obb-mini.yaml`，本卷统一使用 `cfg/yolo-obb.yaml`。先在 `ch07/cfg/` 下复制一份 `yolo-obb-mini.yaml`，将副本改名为 `yolo-obb.yaml`。原文件保留，方便后续对照。

打开新的 `cfg/yolo-obb.yaml` 文件，修改两个地方。

第一，将类别数设为 DOTA 的 15 类：`nc: 15`，第二，将最后一层的 `SimpleHead` 替换为 `OBB`：

``` yaml
# OBB 旋转框检测头
- [[15, 18, 21], 1, OBB, [nc]]
```

这里的 `[15, 18, 21]` 对应当前 YAML 中 Neck 输出的三个尺度 P3、P4、P5，其通道数分别是 `64、128、256`。这些层索引与通道数都依赖当前的网络配置；如果以后调整了 YAML 的层结构，就需要重新核对。

> **修炼提示：** 后面构造模型时，我们会使用 `nc=len(class_names)`，基于数据集配置获取类别数，而不是在代码中写死。YAML 中的 `nc: 15` 仍然保留，作为当前模型配置的默认值。对于本卷使用的 DOTA 配置，`len(class_names)` 应当为 15。

### 7.6.3 自动测量 `stride`

前面已经介绍过，`make_anchors()` 不仅需要特征图的尺寸，还需要每个尺度对应的`stride`。当前网络的三个尺度通常分别为8、16、32，但与其把这些值直接写死，不如在完成模型构建之后，根据模型的实际结构自动把`stride`测量出来。

如何自动测量呢？构造一个张量，在模型里跑一遍前向传播，拿到特征图输出层的输出张量形状，自然就可以算出`stride`了。

打开 `ch07/model.py`，在 `DetectionModel.__init__` 中，完成 `self.model` 构建之后，加入以下代码：

``` python
        # 自动测量检测头各个尺度的 stride
        m = self.model[-1]  # 当前配置的最后一层是检测头

        if isinstance(m, (Detect, OBB)):
            s = 256  # 用于测量的虚拟输入尺寸

            def _forward_feat(x):
                # 此时模型处于训练模式，检测头会返回训练阶段的输出
                result = self.forward(x)

                # OBB 训练时返回 (各尺度预测列表, angle)，这里只取预测列表
                # Detect 训练时直接返回各尺度预测列表
                return result[0] if isinstance(result, tuple) else result

            # 用一个 256×256 的虚拟输入跑一次前向传播
            feats = _forward_feat(torch.zeros(1, ch, s, s))

            # 输入尺寸除以各尺度特征图的高度，得到对应的 stride
            m.stride = torch.tensor([s / feat.shape[-2] for feat in feats])

            # 保存到 DetectionModel，供模型其他部分读取
            self.stride = m.stride

            # 必须在 stride 设置完成后，再初始化检测头偏置
            m.bias_init()
```

`stride` 表示输入图像与特征图在空间尺寸上的缩小比例。假设输入尺寸为 `256×256`，某个特征图的高度为 `32`，那么该尺度的步长就是 `256 / 32 = 8`。

自动计算 `stride` 的好处不言而喻，如果以后调整了网络的结构，步长可以随实际特征图尺寸变化，不必继续沿用错误的手写值，也不必去手动修改。

这里使用高度计算，是因为当前特征图在高、宽两个方向采用相同的下采样比例。

代码的执行顺序也要留心一下：我们是**先计算出 `stride`，再调用 `bias_init()`。** 因为分类分支的偏置初始化会使用 `stride`；如果仍然使用初始化时的全零占位值，就会导致初始化计算不正确。

这里的 `_forward_feat()` 是一个内部方法，他能够统一两种检测头的训练输出形式。`Detect` 训练时返回各尺度预测列表，而 `OBB` 返回 `(预测列表, angle)`。我们只需要预测列表来读取特征图尺寸，因此在 OBB 的情况下取 `result[0]` 即可。

### 7.6.4 在 `main.py` 中验证模型结构

修改完成后，不要急着接入真实数据。先确认 YAML 已经正确解析，模型的最后一层确实是 OBB，且步长与输出通道数符合预期。

这里我们让函数返回模型，后续真实数据验证可以直接复用它，避免重复构建模型。

在 `ch07/main.py` 中添加独立的验证函数：

``` python
import torch
from model import DetectionModel

def validate_model_structure():
    """检查 YAML 是否成功构建 OBB 检测头，以及关键配置是否正确。"""

    model = DetectionModel(
        "cfg/yolo-obb.yaml",
        nc=15,
        verbose=True)

    # 模型最后一层应当是 OBB
    head = model.model[-1]

    print(f"\n检测头类型：{type(head).__name__}")
    print(f"检测头 stride：{model.stride.tolist()}")
    print( f"nc={head.nc}, reg_max={head.reg_max}, "
        f"nl={head.nl}, no={head.no}")
        
    return model
```

运行后，重点检查三项：

-   检测头类型是 `OBB`，而不是 `Detect` 或 `SimpleHead`。
-   `stride` 是 `[8, 16, 32]`。
-   `no=79`，因为 `15 + 4 × 16 = 79`。这个数值表示回归分支与分类分支拼接后的原始输出通道数，不包含OBB 单独预测的角度。

如果这三项都符合预期，说明新的检测头已经接入模型构建流程。接下来，我们再用真实数据检查它在训练模式和推理模式下的输出。

------------------------------------------------------------------------

## 7.7 用真实的 DOTA8 跑通端到端

模型结构已经接通，接下来使用上一卷写好的 `build_dota8_loader()`，检查真实图片能否顺利通过整个网络。

在 `ch07/main.py` 中加入以下函数。它会读取一个真实 batch，先检查训练模式的输出，再切换到推理模式检查解码后的结果。

``` python
from dataset import build_dota8_loader
from model import DetectionModel


def run_real_data_inference(model):
    """使用真实图片检查 OBB 的训练输出和推理输出。"""

    # 加载准备好的数据
    loader, dataset, class_names = build_dota8_loader(batch_size=2)

    # DOTA 使用 15 类配置，确保数据集类别名与模型配置一致
    assert len(class_names) == 15, (f"当前类别名数量为 {len(class_names)}，预期应为 15")

    # 取一个 batch；targets 和 paths 在本次形状检查中暂时用不到
    images, targets, paths = next(iter(loader))
    print(f"输入图片：{list(images.shape)}")

    # ---------- 训练模式 ----------
    model.train()
    outputs = model(images)

    # OBB 训练时返回两个部分：1. 各尺度的回归分数与类别分数； 2. 展平并拼接后的角度预测
    feats_list, angle = outputs

    for i, feat in enumerate(feats_list):
        print(f"  P{i + 3}：{list(feat.shape)}")
    print(f"  angle：{list(angle.shape)}")

    # ---------- 推理模式 ----------
    model.eval()
    with torch.no_grad():
        preds = model(images)

    print(f"推理输出：{list(preds.shape)}")

    # 返回给后续的可视化函数使用
    return images, preds, class_names
```

这里的 `feats_list` 是一个列表，里面保存三个尺度的预测结果。每个尺度的输出都由回归分支 `cv2`
和分类分支 `cv3` 沿通道维拼接而成。当前 `nc=15`、`reg_max=16`，所以每个尺度的原始输出通道数是 `79`，预期输出为：

``` text
输入图片：[2, 3, 640, 640]
  P3：[2, 79, 80, 80]
  P4：[2, 79, 40, 40]
  P5：[2, 79, 20, 20]
  angle：[2, 1, 8400]
```

这里的 `angle` 已经经过 `sigmoid` 和线性映射，成为约定角度区间 `(-π/4, 3π/4)` 内的角度值。

训练模式下，检测头保留三个尺度的回归与分类预测，并把角度作为独立张量返回。后续的损失函数需要根据真实标签处理这些预测，因此这里不提前执行 DFL 和边界框解码。

切换到 `eval()` 后，检测头会执行推理解码：回归分数经过 DFL 得到四个距离，再结合锚点与角度计算旋转框；类别分数经过 `sigmoid` 转换为概率。预期输出形状为：`[2, 20, 8400]`。这 `20`个通道分别是：4个位置数据 cx、cy、w、h;  15 个类别概率；1个角度。`8400` 是三个尺度的锚点总数。

到这里，检测头已经可以接收真实图片并输出符合预期形状的旋转框预测。

---

## 7.9 随机权重下的预测结果

尚未经过训练的模型会预测出什么？为了直观看到检测头输出的框，可以把推理结果画在输入图片上。

### 7.9.1 绘制旋转框

在 `ch07/main.py` 中加入以下函数。这里继续复用上一卷的
`xywhr2xyxyxyxy()`，将旋转框参数转换成四个顶点，再用 Matplotlib 绘制。

在 `ch07/main.py` 文件顶部补充绘图相关的导入：

```python
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from ops import xywhr2xyxyxyxy
```
然后加入 `visualize_untrained_predictions`函数：

```python
def visualize_untrained_predictions(images, preds, top_k=20):
    """将未经训练的模型预测框绘制在第一张输入图片上。"""

    # 第一张输入图片，形状为 (H, W, 3)，像素值在 [0, 1] 附近
    image = images[0].detach().cpu().permute(1, 2, 0).numpy()

    # 取这张图片的预测结果：(20, 8400)
    pred = preds[0].detach().cpu()

    # 前 4 个通道是框参数，中间是类别概率，最后一个是角度
    boxes = pred[:4].T
    scores = pred[4:-1].max(dim=0).values
    angles = pred[-1]

    # 取类别分数最高的少量候选框
    k = min(top_k, scores.numel())
    indices = scores.topk(k).indices

    # 拼成 (cx, cy, w, h, angle)，再转换为四个顶点
    xywhr = torch.cat(
        (boxes[indices], angles[indices].unsqueeze(1)),
        dim=1).numpy()
    corners = xywhr2xyxyxyxy(xywhr)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(image)

    for points in corners:
        ax.add_patch(Polygon(
            points,
            closed=True,
            fill=False,
            linewidth=1))

    # 图像坐标系的 y 轴向下
    ax.set_xlim(0, image.shape[1])
    ax.set_ylim(image.shape[0], 0)
    ax.axis("off")

    out_path = Path("runs/visualize/untrained_obb.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"可视化结果已保存：{out_path}")
```

这里使用了我们之前写的 `xywhr2xyxyxyxy()`函数，把 `(cx, cy, w, h, angle)` 转换成四个顶点，再交给 Matplotlib 绘制。模型输出的框坐标已经是像素尺度，因此可以直接叠加在同一张 `640×640` 输入图片上。

为什么选取得分最高的 20 个框，而不是画出全部 8400 个？因为如果在 `640×640` 的图片上把8400个框全部画出来，那图像就几乎被框占满了，有兴趣的读者可以自行调整 `top_k` 参数的值，看看绘制不同数量的预测框的效果。

在完成上面两个函数后，将 `main` 函数修改为：

```python
def main():
    model = validate_model_structure()
    images, preds = run_real_data_inference(model)
    visualize_untrained_predictions(images, preds)


if __name__ == "__main__":
    main()
```

运行后，打开 `runs/visualize/untrained_obb.png`，就能看到未经训练的 OBB 检测头给出的候选框。

当然，这些框的位置、大小和角度还没有通过真实检测损失得到校正，不能据此判断检测精度。

### 炼器笔记

> *法眼开则器活；器活则能辨形、能定界、能分向。*

现在，网络已经可以对每个锚点输出类别分数、边界框和角度，但它还不知道哪些锚点应该负责检测哪些目标。

下一步需要建立预测与真实标注之间的联系：哪些锚点应该负责某个目标，预测结果与真实标注相差多少，以及如何根据误差更新模型参数。这正是标签分配、损失函数和优化器要解决的问题。



## 练功房：动手实验

下面三个实验可以帮助你理解检测头的继承关系、DFL 的输出范围，以及为什么要为不同的框解码方式保留接口。实验前先备份相关代码；每次只修改一个地方，完成后恢复原设置。

### 实验 1：把 OBB 换回 `Detect`

将 `cfg/yolo-obb.yaml` 最后一行暂时改为：

```yaml
- [[15, 18, 21], 1, Detect, [nc]]
```

重新构建模型，并在推理模式下检查输出形状：

```python
model = DetectionModel("cfg/yolo-obb.yaml", nc=15, verbose=False)
model.eval()

with torch.no_grad():
    out = model(torch.randn(1, 3, 640, 640))

print(out.shape)
```

预期输出为 `(1, 19, 8400)`。与 OBB 的 `(1, 20, 8400)` 相比，少掉的一个通道就是角度；同时，`Detect` 不再构建 `cv4` 角度分支。

注意：此时不要直接运行上面的 `main()`，因为 `validate_model_structure()` 会检查当前配置是否为 OBB，而真实数据可视化部分也假设最后一个通道是角度。

实验完成后，将 YAML 恢复为 `OBB`。

### 实验 2：改变 `reg_max`

将 `Detect.__init__()` 中的：

```python
self.reg_max = 16
```

暂时改为：

```python
self.reg_max = 8
```

重新构建 OBB 模型，观察检测头的原始输出通道数。由于每个方向现在只有 8 个候选值：

- 回归分支的输出通道从 `4 × 16 = 64` 变成 `4 × 8 = 32`；
- 回归与分类拼接后的通道数从 `79` 变成 `32 + 15 = 47`；
- DFL 使用的候选值编号变成 `[0, 1, ..., 7]`。

但推理输出仍然是 `(B, 20, 8400)`：DFL 最终仍为四个方向各解码出一个距离，角度和类别数也没有改变。

理论上，每个方向的期望值位于 `0` 到 `7` 之间；映射回原图时还要乘以对应的 `stride`。例如步长为 8 时，单方向距离的理论上限约为 `7 × 8 = 56` 个像素。

实验完成后，将 `reg_max` 恢复为 16。

***

## 下卷预告：从预测走向学习

现在，网络已经能够输出预测，但还不知道哪些锚点应该负责检测哪些目标。下一部分将开始解决正负样本分配问题：在大量候选锚点中，为真实目标选择合适的正样本，并据此构建监督信号。

> 法眼已开，然八千四百个锚点齐声喧哗：谁是正样本，谁是负样本？
> 
> 欲知如何分辨，且听下回分解*


# TensorBoard

https://docs.pytorch.org/tutorials/recipes/recipes/tensorboard_with_pytorch.html

https://zhuanlan.zhihu.com/p/2113015418428319129

https://docs.pytorch.org/docs/2.16/utils/tensorboard.html

TensorBoard 是一个用于机器学习实验的可视化工具包。TensorBoard 可以跟踪和可视化损失、准确率等指标，展示模型计算图、查看直方图、显示图像等。

现在让我们尝试在 PyTorch 中使用 TensorBoard！在记录任何内容之前，我们需要创建一个 SummaryWriter 实例。


```python
import torch
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter()
```

`Writer` 默认会输出到 `./runs/` 目录。

`SummaryWriter` 的文档
```commandline
https://docs.pytorch.org/docs/2.16/utils/tensorboard.html
```

# Log Scalars（记录标量）

用于记录和可视化随训练步数变化的单个数值，例如损失、准确率、学习率等，是监控模型训练过程最常用的方式之一。

这里的 Scalar（标量） 指单个数值，而不是向量、矩阵或其他多维数据。

要记录标量值，请使用 `add_scalar(tag, scalar_value, global_step=None, walltime=None)`

我这里的完整的代码在 [fashion_mnist_torch.py](fashion_mnist_torch.py)

```python
# 记录损失值
writer.add_scalar("Loss/train", train_loss, t)
```

如果我想把两个损失曲线放到一起对比， 可以用`add_scalars(main_tag, tag_scalar_dict, global_step=None, walltime=None)`

如果想了解更多， 可以看下面的文档
```commandline
https://docs.pytorch.org/docs/main/utils/tensorboard.html
```
```python
writer.add_scalars("generalization curves", {
            "Training loss": train_loss,
            "Validation loss": test_loss,
        },
        t)
```

调用 `flush()` 方法，确保所有尚未写入的事件都被写入磁盘。

`flush()` 不会关闭 SummaryWriter，调用后仍然可以继续记录数据。

如果需要立即将日志写入磁盘，可以手动调用 flush()，但不建议频繁调用。

close() 会将尚未写入的数据刷新到磁盘，并释放相关资源。因此，训练结束时直接调用 close() 即可，不必额外调用 flush()。

```python
writer.close()
```

# 运行 TensorBoard 

安装 TensorBoard

```commandline
pip install tensorboard
```

现在，启动 TensorBoard, 在当前 python文件的位置打开 `cmd`， 运行下面的命令

```commandline
tensorboard --logdir=runs
```
参数 logdir 用于指定 TensorBoard 读取事件文件的目录。TensorBoard 会递归遍历以 logdir 为根目录的文件夹结构，查找 .`*tfevents.*` 文件。

打开 `http://localhost:6006/` , 可以打开TensorBoard仪表盘， 默认端口是6006， 如果6006被占用了， TensorBoard会用别的端口。

以终端输出的地址为准
![运行TensorBoard](img/运行TensorBoard.png)

![TensorBoard仪表盘.png](img/TensorBoard仪表盘.png)

在训练过程中，如果想查看最新的训练损失，可以点击仪表盘右上角的刷新按钮（Last Updated）。

也可以点击齿轮图标，开启 Reload data（自动重新加载数据），并通过 Reload period 设置刷新间隔，最短为 30 秒。

![仪表盘自动刷新.png](img/仪表盘自动刷新.png)


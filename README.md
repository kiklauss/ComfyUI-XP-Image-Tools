# ComfyUI XP Image Tools

两个用于图像铺开与裁回的 ComfyUI 节点，位于 `XP/Image` 分类。

## 图像铺开 · Image Expand

按指定方向和比例铺开输入图像，输出扩展后的图像。

| 输入或参数 | 说明 |
| --- | --- |
| image | 输入图像。 |
| 布局 | 右下铺开，或四边铺开。 |
| 单边百分比 | 每个选中方向增加的比例。水平方向按原宽计算，垂直方向按原高计算。 |

![图像铺开节点](docs/image-expand.png)

## 图像裁回 · Image Crop Back

输入一张处理后的完整铺开图像，自动识别水平和垂直方向的重复范围，裁出一个重复单元。无需提供原图、分块坐标或目标裁切尺寸。

| 输入或参数 | 说明 |
| --- | --- |
| image | 处理后的完整铺开图像。 |
| 算法 | 可选轮廓选源或差值软擦。 |

![图像裁回节点](docs/image-crop-back.png)

## 安装

将仓库目录放入 ComfyUI 的 `custom_nodes` 目录。在本仓库目录，用运行 ComfyUI 的 Python 环境安装依赖：

```sh
python -m pip install -r requirements.txt
```

重启 ComfyUI，在添加节点菜单中搜索 `Image Expand` 和 `Image Crop Back`。节点沿用 ComfyUI 环境中的 PyTorch。CPU 路径支持上述两种裁回算法。

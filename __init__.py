from .nodes import ImageCropBack, ImageExpand

NODE_CLASS_MAPPINGS = {
    "XPImageExpand": ImageExpand,
    "XPImageCropBack": ImageCropBack,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "XPImageExpand": "图像铺开 · Image Expand",
    "XPImageCropBack": "图像裁回 · Image Crop Back",
}

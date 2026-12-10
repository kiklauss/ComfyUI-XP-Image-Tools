import logging
from time import perf_counter

import numpy as np
import torch

from .auto_restore import PeriodicTTPError, restore_array_auto

CATEGORY = "XP/Image"
NEW = "轮廓选源"
OLD = "差值软擦"

def _validate_image(image: torch.Tensor, name: str = "image") -> None:
    if not isinstance(image, torch.Tensor) or image.ndim != 4:
        raise PeriodicTTPError(
            f"{name} 必须是 ComfyUI IMAGE，形状应为 [批次, 高, 宽, 通道]。"
        )
    if image.shape[0] < 1 or image.shape[1] < 1 or image.shape[2] < 1:
        raise PeriodicTTPError(f"{name} 不能为空。")


class _LegacyRestore:
    def restore(self, image: torch.Tensor):
        _validate_image(image)
        if image.shape[0] < 1 or image.shape[-1] < 3:
            raise PeriodicTTPError("输入图片为空或不是 RGB 图像。")

        restored_images: list[torch.Tensor] = []
        output_shape: tuple[int, int] | None = None
        for index, item in enumerate(image):
            source = np.clip(
                np.rint(
                    item.detach().cpu().numpy()[:, :, :3] * 255.0
                ),
                0,
                255,
            ).astype(np.uint8)
            restored, detail = restore_array_auto(source)
            restored_u8 = np.clip(
                np.rint(restored),
                0,
                255,
            ).astype(np.uint8)

            shape = (
                int(detail["output_height"]),
                int(detail["output_width"]),
            )
            if output_shape is None:
                output_shape = shape
            elif shape != output_shape:
                raise PeriodicTTPError(
                    "同一批次检测到了不同的回位尺寸："
                    f"第1张为 {output_shape[1]}×{output_shape[0]}，"
                    f"第{index + 1}张为 {shape[1]}×{shape[0]}。"
                    "不同尺寸无法组成同一个 ComfyUI IMAGE 批次，"
                    "请分开处理。"
                )

            restored_images.append(
                torch.from_numpy(
                    restored_u8.astype(np.float32) / 255.0
                )
            )

        output = torch.stack(restored_images, dim=0)
        output = output.to(device=image.device, dtype=image.dtype)
        return (output,)


class ImageExpand:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("铺开图",)
    FUNCTION = "prepare"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "布局": (["右下铺开", "四边铺开"],),
            "单边百分比": ("FLOAT", {"default": 15.0, "min": 1.0, "max": 45.0}),
        }}

    def prepare(self, image, 布局, 单边百分比):
        _validate_image(image)
        _, height, width, _ = image.shape
        dx = max(1, round(width * 单边百分比 / 100))
        dy = max(1, round(height * 单边百分比 / 100))
        symmetric = 布局 == "四边铺开"
        rows = torch.arange(-dy if symmetric else 0, height + dy, device=image.device) % height
        cols = torch.arange(-dx if symmetric else 0, width + dx, device=image.device) % width
        return (image[:, rows[:, None], cols[None, :], :],)


class ImageCropBack(_LegacyRestore):
    CATEGORY = CATEGORY
    FUNCTION = "restore"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图像",)
    DESCRIPTION = "从处理后的铺开图像中自动确定裁回范围，输出裁回后的图像。"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "算法": ([NEW, OLD],)}}

    def restore(self, image, 算法):
        if 算法 == OLD:
            return super().restore(image)
        _validate_image(image)
        if not len(image) or image.shape[-1] < 3:
            raise ValueError("请输入 RGB 图像。")
        from .contour.contour_restore import contour_cost
        from .contour.period_selection import restore_with_period_selection
        from .contour.acceleration import acceleration_session

        outputs = []
        started = perf_counter()
        with acceleration_session("auto") as accelerator:
            for item in image:
                pixels = item[..., :3].detach().to(device="cpu", dtype=torch.float32).numpy()
                source = np.clip(np.rint(pixels * 255), 0, 255).astype(np.uint8)
                result = restore_with_period_selection(source,
                                                       cost_builder=contour_cost)
                restored = torch.from_numpy(np.array(result.image, copy=True)).float().div_(255)
                if outputs and restored.shape != outputs[0].shape:
                    raise ValueError("批次中的花回尺寸不同，请分开裁回。")
                outputs.append(restored)
        output = (outputs[0].unsqueeze(0) if len(outputs) == 1 else torch.stack(outputs)).to(image)
        logging.getLogger(__name__).info(
            "TTP 裁回 %.2fs | %s | %sx%s | %s",
            perf_counter() - started, accelerator.info["detection_backend"],
            output.shape[2], output.shape[1], accelerator.info.get("fallback_reason") or "",
        )
        return (output,)

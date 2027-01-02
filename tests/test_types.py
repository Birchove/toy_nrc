# pytest：Python 常用测试框架，自动发现并运行 test_ 开头的函数。
import pytest
import torch

from toy_nrc.types import Camera, MaterialTable, RayBatch, resolve_device


def test_resolve_device_auto() -> None:
    """验证自动设备解析只会返回 mps 或 cpu。"""
    device = resolve_device("auto")
    assert device.type in {"mps", "cpu"}


def test_camera_rejects_invalid_params() -> None:
    """验证 Camera 会拒绝非正分辨率和越界视场角。"""
    # pytest.raises(Exc)：上下文管理器，断言缩进块内必须抛出指定异常，否则测试失败。
    with pytest.raises(ValueError):
        Camera((0.0, 1.0, 3.5), (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), 40.0, 0, 256)
    with pytest.raises(ValueError):
        Camera((0.0, 1.0, 3.5), (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), 180.0, 256, 256)


def test_material_table_checks_shape_and_dtype() -> None:
    """验证 MaterialTable 会校验张量形状与 float32 精度。"""
    # torch.zeros(shape, dtype=...)：按给定形状和数据类型创建全 0 张量。
    with pytest.raises(ValueError):
        MaterialTable(
            names=("wall", "light"),
            albedo=torch.zeros((1, 3), dtype=torch.float32),
            emission=torch.zeros((2, 3), dtype=torch.float32),
        )
    with pytest.raises(TypeError):
        MaterialTable(
            names=("wall",),
            albedo=torch.zeros((1, 3), dtype=torch.float64),
            emission=torch.zeros((1, 3), dtype=torch.float32),
        )


def test_ray_batch_count() -> None:
    """验证 RayBatch.count 能正确返回光线批次大小。"""
    device = resolve_device("auto")
    # torch.tensor(data, device=...)：从 Python 列表构造张量并放到目标设备；
    # .expand(8, 3)：零拷贝广播视图，把 [1, 3] 逻辑扩展为 [8, 3]。
    rays = RayBatch(
        origin=torch.zeros((8, 3), device=device),
        direction=torch.tensor([[0.0, 0.0, -1.0]], device=device).expand(8, 3),
    )
    assert rays.count == 8
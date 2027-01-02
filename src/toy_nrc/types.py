"""
toy_nrc 的核心 tensor 数据契约.

Global conventions:
- 批处理布局：第 0 维为批次维 N (或三角形数 T、材质数 M、光源三角形数 L
- 精度约定：浮点统一使用 float32; 索引使用 long; 掩码使用 bool
- 颜色空间：线性 HDR RGB, 形状 [..., 3]
    1. 线性的HDR, RGB, 指计算过程中统一使用线性颜色空间, 最后输出才进行归一化, 转化等
    2. [..., 3] 是一种省略写法, 前面维度数任意, 而最后一维一定是3(即RGB)
    3. 接上条; [3] 一个RGB颜色; [N, 3] N个RGB颜色; [H, W, 3] 一张H*W的RGB图像; [N, S, 3] N组, 每组S个RGB颜色
- 方向约定: 均为单位向量; wi 和 wo 都从着色点向外指向各自的端点, 即入射光线指向光源, 出射光线指向眼睛
- 法线约定: Scene.normals 为 CCW(即逆时针, 也即右手系) 几何法线; HitBatch.normal 始终朝向 wo 同侧(即法线始终朝向观察者方向), 便于BSDF计算
"""

# 延迟求值, 运行时视作字符串, 避免前向引用报错.
from __future__ import annotations

# dataclass: 自动生成 __init__ / __repr__ / __eq__ 等样板代码的装饰器 (即构造函数, 对象打印, 对象比较)
from dataclasses import dataclass

# torch
import torch
from torch import Tensor


def resolve_device(preferred: str = "auto") -> torch.device:
    """解析计算设备：'auto' 在 Apple Silicon 上优先选用 MPS, 否则回退到 CPU。"""
    if preferred == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device("auto")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS当前环境不可用")
    return device


# dataclass相关内容, 见learning_notes/dataclass
@dataclass(frozen = True, slots = True)
class Camera:
    """针孔摄像机参数"""
    origin: tuple[float, float, float]
    look_at: tuple[float, float, float]
    up: tuple[float, float, float]
    vfov_deg: float

    # 渲染图像的尺寸
    width: int
    height: int

    # __post_init__: dataclass 在自动生成的 __init__ 执行完后调用的hook, 常用于参数校验, 名称不可变
    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"分辨率非法：{self.width}x{self.height}")
        if not (0.0 < self.vfov_deg < 180.0):
            raise ValueError(f"vfov_deg 必须在 (0, 180) 内，当前为 {self.vfov_deg}")


@dataclass(frozen = True, slots = True)
class MaterialTable:
    # tuple[str, ...] 表示任意长度的字符串元组（省略号表示元素个数不固定）。
    names: tuple[str, ...]  # 长度 M, 即材质数量为M
    albedo: Tensor          # [M, 3] float32，线性反射率 Kd
    emission: Tensor        # [M, 3] float32，线性自发光 Ke

    def __post_init__(self) -> None:
        m = len(self.names)
        # Tensor.shape 返回各维度长度元组；Tensor.dtype 返回元素数据类型；torch.float32 为单精度浮点。
        if self.albedo.shape != (m, 3) or self.emission.shape != (m, 3):
            raise ValueError("MaterialTable 张量形状必须为 (len(names), 3)。")
        if self.albedo.dtype != torch.float32 or self.emission.dtype != torch.float32:
            raise TypeError("MaterialTable 张量必须为 float32。")


@dataclass(frozen=True, slots=True)
class Scene:
    """三角化后的场景数据，保存几何、材质表、光源三角形与包围盒。"""
                            #  T 是三角形总数
    vertices: Tensor        # [T, 3, 3] float32，三角形三个顶点, 每个顶点都有x, y, z三个坐标
    normals: Tensor         # [T, 3] float32，每个三角形的单位几何法线（CCW 缠绕）
    areas: Tensor           # [T] float32，三角形面积, Monte Carlo 积分依赖面积计算概率
    mat_ids: Tensor         # [T] long，此三角形对应的材质编号
    materials: MaterialTable        # 具体材质参数, 供索引
                            #  L, 发光三角形的数量
    light_tri_ids: Tensor   # [L] long，发光三角形的索引
    light_total_area: float # 所有发光三角形面积总和
                            # Bounding box 在x, y, z三个方向上最小值
    bbox_min: Tensor        # [3] float32（供后续 NRC / HashGrid 坐标归一化）
    bbox_max: Tensor        # [3] float32

    # 不直接维护成属性字段, 因为可以通过vertices推出来, 节省存储同时, 提供便捷访问方式
    # @property：把无参方法暴露为只读属性，调用方式为 scene.device 而非 scene.device()
    @property
    def device(self) -> torch.device:
        """返回场景张量所在的计算设备。"""
        return self.vertices.device

    @property
    def num_triangles(self) -> int:
        """返回场景中的三角形总数 T。"""
        return int(self.vertices.shape[0])


@dataclass(frozen=True, slots=True)
class RayBatch:
    """一批并行追踪的光线。"""

    origin: Tensor          # [N, 3] float32，光线起点
    direction: Tensor       # [N, 3] float32，单位方向向量
                            # 射线参数, 规定最近最远相交距离
    t_min: float = 1e-4     # 最小有效相交距离，避免自相交 (self-intersection)
    t_max: float = float("inf")

    @property
    def count(self) -> int:
        """返回本批光线数量 N。"""
        return int(self.origin.shape[0])


@dataclass(frozen=True, slots=True)
class HitBatch:
    """光线批量的求交结果。"""

    valid: Tensor           # [N] bool，是否命中场景
    t: Tensor               # [N] float32，命中距离；未命中为 inf
    position: Tensor        # [N, 3] float32，交点世界坐标
    normal: Tensor          # [N, 3] float32，朝向 -ray.direction 的单位法线
    front_face: Tensor      # [N] bool，是否命中几何正面
    tri_id: Tensor          # [N] long，命中三角形索引；未命中为 -1
    mat_id: Tensor          # [N] long，命中材质索引；未命中为 -1


@dataclass(frozen=True, slots=True)
class LightSample:
    """面光源上的面积采样结果，供 NEE(见learning_notes/nee) 直接光照计算使用。"""

    position: Tensor        # [N, 3] float32，光源表面采样点
    normal: Tensor          # [N, 3] float32，光源几何法线
    emission: Tensor        # [N, 3] float32，光源线性辐亮度 Ke
    pdf_area: Tensor        # [N] float32，面积测度 PDF（1 / 总发光面积）
    valid: Tensor           # [N] bool，采样是否有效


# 训练数据批次, 保存神经网络学习所需的输入条件和目标答案
@dataclass(frozen=True, slots=True)
class CacheSampleBatch:
    """NRC 训练样本批次契约：由 integrator.py 产出，由 cache.py 消费。"""
                # question
    position: Tensor         # [B, 3] float32，训练样本世界坐标
    direction: Tensor        # [B, 3] float32，单位 wo（当前着色点指向前一跳顶点）
    normal: Tensor           # [B, 3] float32，朝向 wo 的单位法线
    albedo: Tensor           # [B, 3] float32，表面线性 albedo（用于 factorization）
                # ans
    target_radiance: Tensor  # [B, 3] float32，已 detach 的线性训练目标


@dataclass(frozen=True, slots=True)
class RenderConfig:
    """单次渲染运行的基础配置。"""

    width: int = 256
    height: int = 256
    spp: int = 64            # 每像素采样数 (samples per pixel)
    max_bounces: int = 6     # 最大弹射次数
    seed: int = 42
    device: str = "auto"
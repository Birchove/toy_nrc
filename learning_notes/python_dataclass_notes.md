# Python `dataclass` 简明笔记

`dataclass` 是 Python 标准库 `dataclasses` 提供的装饰器，适合定义主要用于**保存和传递数据**的类。它可以根据类的字段声明，自动生成构造函数、对象表示等常用方法，减少样板代码。

## 1. 基本用法

```python
from dataclasses import dataclass

@dataclass
class Ray:
    origin: tuple[float, float, float]
    direction: tuple[float, float, float]

ray = Ray((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
print(ray)
# Ray(origin=(0.0, 0.0, 0.0), direction=(0.0, 0.0, 1.0))
```

仅声明字段及其类型，`dataclass` 默认会生成常用方法：

- `__init__()`：根据字段生成构造函数。
- `__repr__()`：生成便于调试的对象字符串表示。
- `__eq__()`：生成基于字段值的相等比较。

类型注解主要用于说明字段类型；它本身通常不会在运行时自动验证传入值的类型。

## 2. 常见参数

在 `@dataclass(...)` 中，常用参数包括：

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `init` | `True` | 是否自动生成 `__init__()`。 |
| `repr` | `True` | 是否自动生成 `__repr__()`。 |
| `eq` | `True` | 是否自动生成 `__eq__()`。 |
| `order` | `False` | 是否生成大小比较方法，如 `<`、`<=`、`>`、`>=`；按字段声明顺序比较。 |
| `frozen` | `False` | 是否禁止给实例字段重新赋值，使实例表现为不可变对象。 |
| `slots` | `False` | 是否通过 `__slots__` 固定实例属性，通常可以减少内存开销，并禁止添加未声明的实例属性。 |
| `kw_only` | `False` | 是否将字段设为仅限关键字参数，构造时必须使用 `字段名=值`。 |

例如：

```python
@dataclass(frozen=True, slots=True)
class Ray:
    origin: tuple[float, float, float]
    direction: tuple[float, float, float]

ray = Ray((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
ray.origin = (1.0, 0.0, 0.0)  # 报错：frozen=True，不允许重新赋值
ray.extra = 123              # 报错：slots=True，不允许添加未声明的属性
```

### `frozen=True` 的注意事项

`frozen=True` 提供的是**浅层不可变性**：它禁止重新绑定字段，但不会让字段引用的对象本身也变得不可变。

例如，若字段是 PyTorch Tensor，仍然可以修改 Tensor 内部的数据：

```python
@dataclass(frozen=True)
class Sample:
    value: Tensor

sample.value = another_tensor  # 报错：不能重新赋值
sample.value[0] = 1.0          # 允许：Tensor 内部仍可修改
```

## 3. 字段默认值与 `default_factory`

字段可以设置默认值：

```python
@dataclass
class Material:
    roughness: float = 0.5
    metallic: float = 0.0
```

对于列表、字典等可变对象，不要直接把它们写成共享的默认值。应使用 `field(default_factory=...)`，为每个实例创建独立对象：

```python
from dataclasses import dataclass, field

@dataclass
class Scene:
    material_names: list[str] = field(default_factory=list)
```

`field()` 还可以设置 `repr`、`compare`、`init` 等单个字段的行为。

## 4. 在 NRC 项目中的用法

`Ray`、`Hit`、`PathSample` 等主要用于组织和传递数据的结构，可以使用 `dataclass`：

```python
from dataclasses import dataclass
from torch import Tensor

@dataclass(frozen=True, slots=True)
class Ray:
    origin: Tensor
    direction: Tensor
```

这里：

- `dataclass` 自动生成构造函数和其他常用方法。
- `frozen=True` 防止意外替换 `origin` 或 `direction` 字段。
- `slots=True` 限定实例属性，减少对象开销。

这是一种适合数据载体（data container）的简洁写法。需要注意，`frozen=True` 不会阻止对 Tensor 内容的原地修改；若需要保证 Tensor 数据也不被改变，还需要在设计上避免共享可变引用或原地操作。

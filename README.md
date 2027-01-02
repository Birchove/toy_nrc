## 目录结构设计说明

本项目采用 Python 社区推荐的 **`src`-layout**（`src/toy_nrc/`），而不是把代码直接平铺在 `src/` 下，主要基于以下工程考量：

### 1. 为什么在 `src/` 下再套一层 `toy_nrc/`？
- **避免覆盖标准库模块**：规划中的 `types.py` 与 Python 标准库内置的 `types` 模块同名。若将 `src/` 直接加入 `sys.path` 并平铺文件，`src/types.py` 会遮蔽标准库 `types`，导致 `dataclasses`、`typing`、`torch`、`pytest` 等直接报错。
- **避免顶级命名空间污染**：统一使用 `from toy_nrc.xxx import ...` 明确包归属，防止 `cache`、`metrics`、`scene` 等通用模块名与标准库或第三方库发生冲突。
- **兼容现代打包与工具链**：`uv`、`hatchling`、`setuptools` 等工具的标准可编辑安装（editable install）均默认识别以包名命名的目录（`src/<package_name>/`），后续需要脱离 `PYTHONPATH=src` 运行脚本或测试时可直接切换。

### 2. 为什么 Python 3.3+ 之后仍保留 `__init__.py`？
- Python 3.3（PEP 420）引入的隐式命名空间包主要用于**跨多个目录/仓库拆分同一个包**（如插件生态）；单一仓库项目使用带 `__init__.py` 的常规包（Regular Package）语义更清晰，也能减少多路径合并查找带来的意外覆盖风险。
- 打包工具、测试收集器与类型检查器对常规包的支持最稳定。
- 后续若需对外收窄公共接口，可直接通过 `__init__.py` 的 `__all__` 显式导出，隐藏内部模块细节。

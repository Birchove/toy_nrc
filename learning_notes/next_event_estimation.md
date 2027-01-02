# Next Event Estimation（NEE，下一事件估计）

## 1. NEE 是什么？

**Next Event Estimation（下一事件估计）** 是路径追踪中用于估计直接光照的一种 Monte Carlo 采样策略。

在普通路径追踪中，光线从着色点出发，按照某种方向分布随机采样。如果这条光线恰好击中光源，就能得到光源的贡献；但当光源很小，或者它只占据很小的立体角时，随机光线可能很难击中它，导致直接光照收敛缓慢、噪声较大。

NEE 的做法是：**在每个着色点，主动从场景中的光源上采样一个点，并直接测试该点与着色点之间是否可见，从而估计光源对当前着色点的直接光照贡献。**

它并不是一种新的光照现象，而是更有针对性的 Monte Carlo 采样方法。

## 2. NEE 如何工作？

以一个面光源为例，在当前着色点 \(x\) 处进行一次 NEE：

1. **采样光源：** 从一个或多个光源表面上随机选取采样点 \(y\)。
2. **建立连接：** 计算从着色点 \(x\) 指向光源点 \(y\) 的方向，以及两点之间的距离。
3. **可见性测试：** 从 \(x\) 朝 \(y\) 发射一条 Shadow Ray（阴影射线）。若两点之间存在遮挡，该样本的贡献为零。
4. **计算贡献：** 若光源点可见，则结合光源辐射亮度、表面 BSDF、两端余弦项、距离衰减和采样 PDF，计算该样本的直接光照贡献。
5. **累积估计：** 使用多个样本的估计值求平均，以获得更稳定的结果。

可以把它与普通路径采样对比：

- **BSDF / 方向采样：** 从着色点随机采样一个方向，再看这条光线最终到达哪里。
- **NEE / 光源采样：** 直接在光源上采样一个点，再检查它是否能照到当前着色点。

两者都在估计光照积分，只是选择的采样分布不同。

## 3. 数学表达

对于着色点 \(x\)，考虑一个面光源上的点 \(y\)。定义：

- \(\mathbf{w}_i = (y-x)/\|y-x\|\)：从着色点指向光源的单位方向。
- \(\mathbf{w}_o\)：从着色点指向观察方向或路径上一顶点的单位方向。
- \(r = \|y-x\|\)：两点间距离。
- \(\mathbf{n}_x\)、\(\mathbf{n}_y\)：着色点与光源点的法线。
- \(f_s(x,\mathbf{w}_i,\mathbf{w}_o)\)：着色点处的 BSDF。
- \(L_e(y,-\mathbf{w}_i)\)：光源沿着指向着色点的方向发出的辐射亮度。
- \(V(x,y)\)：可见性函数；可见时为 1，被遮挡时为 0。

在单面发光的约定下，直接光照可以写成对光源表面积分：

\[
L_{\text{direct}}(x,\mathbf{w}_o)
=\int_{A_{\text{light}}}
L_e(y,-\mathbf{w}_i)
 f_s(x,\mathbf{w}_i,\mathbf{w}_o)
 V(x,y)
 \frac{\max(0,\mathbf{n}_x\cdot\mathbf{w}_i)\,\max(0,\mathbf{n}_y\cdot(-\mathbf{w}_i))}{r^2}
\,dA_y.
\]

其中，余弦项描述两端表面的朝向关系，\(1/r^2\) 来自面积与立体角之间的几何转换。实际实现中，双面发光光源或不同的法线约定可能需要相应调整。

NEE 从光源表面分布 \(p_A(y)\) 中采样点 \(y\)。单个样本的 Monte Carlo 估计为：

\[
\widehat L_{\text{direct}}
=\frac{F(y)}{p_A(y)},
\]

这里 \(F(y)\) 表示上面积分中除 \(dA_y\) 以外的整个被积函数。使用 \(K\) 个独立样本时：

\[
\widehat L_{\text{direct}}
=\frac{1}{K}\sum_{k=1}^{K}\frac{F(y_k)}{p_A(y_k)}.
\]

例如，若在总面积为 \(A\) 的发光表面上均匀采样，则面积测度下的概率密度为：

\[
p_A(y)=\frac{1}{A}.
\]

**PDF（Probability Density Function，概率密度函数）必须参与权重计算。** 采样点出现的概率不同，不能只累加其光照值；除以对应 PDF，才能构成正确的 Monte Carlo 积分估计。

## 4. 为什么 NEE 能降低噪声？

假设场景中有一块很小的面光源：

- 普通方向采样可能把大量样本浪费在不会命中光源的方向上。
- NEE 则直接在光源表面产生样本，不必依赖随机方向恰好击中光源。

因此，在小光源或光源所占立体角较小的场景中，NEE 通常能显著降低直接光照估计的方差。

不过，NEE 并不保证每种场景下都最有效：例如光源样本经常被遮挡，或者表面具有很尖锐的镜面反射瓣时，单独使用光源采样未必理想。

## 5. NEE 与路径追踪、MIS 的关系

NEE 只负责估计当前着色点到光源的**直接光照**。它不会代替完整路径追踪：光线仍然需要继续反弹，才能估计间接光照。

还需要注意一个问题：同一条直接光照路径，既可能由 NEE 采样到，也可能由 BSDF 随机采样后恰好击中光源。如果把两种估计不加区分地直接相加，就可能重复计算同一部分贡献。

**Multiple Importance Sampling（MIS，多重重要性采样）** 用于合理组合不同采样策略，例如光源采样（NEE）和 BSDF 采样。MIS 根据各策略对该样本的 PDF 分配权重，使组合估计保持正确，同时通常能降低方差。

因此，现代路径追踪器常见的做法是：在着色点执行 NEE，同时继续进行 BSDF 采样，并通过 MIS 协调两种策略的贡献。

## 6. 核心概念回顾

- **NEE：** 主动从光源采样，估计当前着色点的直接光照。
- **Shadow Ray：** 用于检查着色点与光源采样点之间是否存在遮挡。
- **PDF：** 描述采样分布；Monte Carlo 估计必须用它修正样本权重。
- **方差降低：** NEE 避免完全依赖随机路径恰好命中光源，尤其有利于小光源场景。
- **MIS：** 组合 NEE 与 BSDF 等不同采样策略，避免重复计数并改善估计效率。

## 参考资料

1. [Physically Based Rendering, 4th Edition — Path Tracing](https://www.pbr-book.org/4ed/Light_Transport_I_Surface_Reflection/Path_Tracing)：介绍路径追踪，并说明对路径末端光源顶点进行专门采样的做法通常称为 NEE。
2. [Physically Based Rendering, 4th Edition — A Better Path Tracer](https://www.pbr-book.org/4ed/Light_Transport_I_Surface_Reflection/A_Better_Path_Tracer)：介绍将光源采样与 BSDF 采样结合，并使用 MIS 加权的路径追踪方法。
3. [University of Saarland — Assignment 4: NEE and MIS](https://graphics.cg.uni-saarland.de/courses/ris-2018/assignments/assignment_nee_mis.pdf)：通过路径追踪作业说明 NEE 的阴影射线测试，以及 NEE 与 BSDF 采样的组合。

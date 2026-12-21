# 从 ABACUS 结构直接预测 H(R)

[English](INFERENCE.md) · [ABACUS 图数据与训练](README_zh.md) · [H0Lite 编译说明](abacus_H0_export/README_zh.md)

如果要从一帧结构得到实空间哈密顿量，使用 `hamgnn_memory`。H0Lite 计算该帧的 H₀ 和 S₀，按原子和周期边组装到共享内存，HamGNN 直接读取图并预测 H(R)。这条路径不需要 SCF 计算、对角化、预先生成的 CSR 或图数据集。

| 已有输入 | 使用入口 | 持久化结果 |
| --- | --- | --- |
| 原始 ABACUS 算例及模型 | `hamgnn_memory` | H(R)、边索引、完成记录 |
| 已有同一帧的 H₀/S₀ 文件及模型 | `hamgnn_from_abacus` | 同上 |
| 只想在 Python 中使用预测结果 | `HamGNNPredictor.predict_graph` 或 `predict` | 无 |
| 需要保存 H₀/S₀ 或生成训练图 | [文件导出与建图](README_zh.md) | CSR、LMDB 或 NPZ，按需生成 |

## 准备输入

```text
cases/0001/
├── INPUT
├── STRU
├── *.upf
└── *.orb
model/
├── config.yaml
└── model.ckpt
```

- 使用正常的 ABACUS LCAO 算例。`INPUT` 指定 `basis_type lcao`、`nspin 1`、`gamma_only 0`，使用模守恒赝势，不开启 SOC 或非共线自旋。`STRU` 需包含显式 `LATTICE_VECTORS`，坐标使用 `Direct` 或 `Cartesian`。各位置块的元素顺序须与 `ATOMIC_SPECIES` 一致。
- `stru_file`、`pseudo_dir` 和 `orbital_dir` 可以指定文件或目录，相对路径从算例目录解析。可保留原有 `KPT`，实空间 H₀/S₀ 不需要它。单独的坐标文件不能确定赝势、轨道和算符。
- 提供训练时的配置和匹配的权重。接口从结构读取元素和原子数，从配置读取 `nao_max`（13、15、27 或 40），并检查轨道壳层和填充位置。请核实权重覆盖这些元素、赝势和基组。接口不会按材料自动挑选模型。
- 使用标量 ABACUS 哈密顿量模型和外部图。`--radius-scale` 是训练数据的外部建图半径系数，默认 1.0。H₀ 默认取 `T+Vnl`，仅当训练时包含局域离子势才使用 `--h0-operator T+Vnl+Vl`。S₀ 为数值原子轨道的重叠矩阵。多线程局域势积分的末位可能随求和次序改变，逐位核对该选项时双方均用单线程。

## 首次运行

在 Linux 上按[编译说明](abacus_H0_export/README_zh.md)构建本次随附的独立源码包。构建需要 C++17、CMake、oneMKL 等依赖。内存模式需要 Linux `memfd_create` 和 Unix 套接字文件描述符传递。较早的仅导出 CSR 的二进制文件需要重新编译。内存模式无需编译 `_fast_h0`。

从 HamGNN 仓库根目录，在与权重匹配的 Python 环境运行。下例假设已分配 8 个 CPU 核，示例半径应按训练设置调整。

```bash
export HAMGNN_H0_MEMORY=/path/to/abacus-h0lite-v311_source/bin/abacus_h0
"$HAMGNN_H0_MEMORY" --version
python -m DFT_interfaces.abacus.hamgnn_memory \
  --config model/config.yaml --checkpoint model/model.ckpt \
  --data-dirs cases/0001 --device cpu --threads 8 \
  --radius-scale 1.0 --output-dir predictions
```

也可用 `--executable /path/to/abacus_h0` 指定程序。默认使用当前仓库的模型代码，可用 `--hamgnn-root` 或 `HAMGNN_ROOT` 指定训练版本的源码根目录。转换器默认与本脚本同目录。若使用 `--interface-dir` 或 `HAMGNN_ABACUS_INTERFACE`，请指向与这两个脚本配套的 `DFT_interfaces/abacus`。

**旧模型兼容性。** 例如，部分早期的 13 槽 Si 模型缺少当前模型构建器要求的 `4e` 特征，直接运行会报 `Insufficient node feature irreps`。请进入训练时的 Python 环境，在上面的命令中加 `--hamgnn-root /path/to/training-checkout`。若训练使用定制构建函数，还需通过 `--builder module:function` 指定受信的原始构建函数。不要修改轨道数或补造特征以绕过检查。切换模型实现请使用新的 Python 进程。

默认只按权重方式反序列化并严格匹配模型参数。仅当自行确认训练检查点可信且需要完整反序列化时，才加 `--trusted-checkpoint`。它不会放宽权重匹配。推理保留模型的 `add_H0` 设置，关闭依赖参考 H 的零点对齐和参考能带计算。若模型本身已加入 H₀，不要再次相加。

## 轨迹与续算

```bash
printf '%s\n' cases/0001 cases/0002 > frames.txt
python -m DFT_interfaces.abacus.hamgnn_memory \
  --config model/config.yaml --checkpoint model/model.ckpt \
  --case-list frames.txt --device cuda --threads 8 --prefetch \
  --radius-scale 1.0 --output-dir trajectory --resume
```

每行一个算例，相对路径以列表文件所在目录为准。也可以传入同目录下由 `INPUT` 指定的结构文件。输出子目录取算例目录名，各帧需使用不同的目录名。

- 默认逐帧调用同一工作进程，适合下一帧依赖当前结果的场景。只复用兼容的数值轨道和双中心积分表。每帧重新读取结构，计算邻域、投影、H₀ 和 S₀。`--oneshot` 每帧重启 H0Lite，模型仍只加载一次。
- 已有整段轨迹时可用 `--prefetch`。它要求 CUDA 和至少两个 CPU 核。8 核示例中，H0Lite 用 7 个线程提前准备下一帧，前台 PyTorch 用 1 个线程，按输入顺序返回。该选项与 `--oneshot` 互斥。
- 每帧写完后才发布结果目录。`--resume` 核对输入、模型、程序、依赖和输出文件记录，包含路径、大小和修改时间。已有结果不匹配时停止，保留原目录。修改文件时不要人为保留原大小与时间戳。
- 原始算例目录保持不变。临时输入和日志在本机 `/tmp` 下处理，用完即清理。H₀、S₀ 和图不会写成中间文件。

## 读取结果

`predictions/0001/` 中有三个文件。

| 文件 | 含义 |
| --- | --- |
| `prediction_hamiltonian.npy` | 单位 Hartree，形状为 `(N + E, nao_max²)`。前 N 行为原子在位块，后 E 行对应周期边。每行按行优先展开。 |
| `edges.npy` | `(E, 5)`，每行是从 0 起算的原子索引 `i, j` 和晶格平移整数 `Rx, Ry, Rz`。第 k 条边对应 H 的第 `N+k` 行。 |
| `complete.json` | `z` 为原子序数序列，`basis` 给出各元素的有效轨道槽位，另含输入、权重、单位、形状及运行记录。 |

净电荷由赝势价电子数与 `INPUT` 的 `nelec`、`nelec_delta` 得到，空穴为正。只有实际使用电荷特征并经过相应训练的模型才有依据预测电荷变化的影响。

## Python 中直接使用 H 和 S

```python
from DFT_interfaces.abacus.hamgnn_memory import HamGNNPredictor

with HamGNNPredictor("model/config.yaml", "model/model.ckpt",
                     device="cpu", threads=8, radius_scale=1.0) as model:
    H, graph = model.predict_graph("cases/0001")
    n = graph.z.numel()
    Hon, Hoff = H[:n], H[n:]
    Son, Soff = graph.Son, graph.Soff
    edges, shifts = graph.edge_index, graph.cell_shift
```

只需两个排列一致的张量时，改用 `H, S = model.predict("cases/0001")`。多帧使用 `model.predict_many(cases)`，每次返回 `(case, H, graph)`。Python 里开启预取前调用 `torch.set_num_threads(1)`，并指定 CUDA。每帧的 CPU 图在下一次调用及工作进程关闭后仍有效，长轨迹应及时释放已消费的图。

## 已经有同帧的 H₀/S₀ 文件

保留原来的 `INPUT`、`STRU`、`OUT.ABACUS` 中的真实 H₀/S₀ 和配套日志。3.11 H0Lite 导出需保留完成标记及其归档日志。3.10 文件没有结构头，须保留同帧的原始 SCF 日志。
普通自洽 H/S 不能替代 H₀/S₀。

```bash
python -m DFT_interfaces.abacus.hamgnn_from_abacus \
  --config model/config.yaml --checkpoint model/model.ckpt \
  --data-dirs exported/0001 --reader auto --threads 8 \
  --radius-scale 1.0 --output-dir from_csr
```

`--reader auto` 在可用时为 3.11 使用[可选 C++ 读取器](README_zh.md)，也可指定 `python` 或 `fast`。只保留 `STRU` 和原始 3.11 H₀/S₀、没有 `INPUT` 和日志的特例，需有标准轨道文件名，显式传入 `--reader fast --bare-charge 0` 中的实际净电荷，自行核实 H₀ 约定和来源。

用 `python -m unittest discover -s DFT_interfaces/abacus/tests -v` 运行测试。若要同时对照真实算例，请设置 `HAMGNN_H0_MEMORY` 和 `HAMGNN_TEST_CASE`，后者指向包含原始输入及同帧 H0Lite 导出的目录。按实际算例设置 `HAMGNN_TEST_NAO_MAX`、`HAMGNN_TEST_RADIUS_SCALE` 和 `HAMGNN_TEST_H0_OPERATOR`，默认值分别为 27、1.0、`T+Vnl`。

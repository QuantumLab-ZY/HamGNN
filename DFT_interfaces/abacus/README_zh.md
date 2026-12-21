# ABACUS 图数据与哈密顿量推理

**[从结构直接预测 H(R)](INFERENCE_zh.md)** · [English](README.md)

已有模型时，用 `hamgnn_memory` 从 `INPUT`、`STRU`、赝势和数值轨道直接预测。
H₀、S₀ 和图在内存中传递，无需电子自洽计算。已有同帧 H₀/S₀ 文件时，
可用 `hamgnn_from_abacus` 跳过导出。中文指南含命令行、Python、批量预取、
断点续算及矩阵行序说明。

以下说明介绍文件导出、图数据和训练标签。建图命令同时支持 ABACUS 3.10
与 3.11 输出，训练图字段和 3.10 调用方式保持不变。

## 1. 目录约定

生成训练图时，普通自洽 H 与 H0/S0 必须位于同一个 `OUT.ABACUS`。
推理时可直接使用新导出的 H0/S0，具体用法见第 4.1 节。

```text
CASE/
├── INPUT
├── STRU
└── OUT.ABACUS/
    ├── running_scf.log
    ├── 普通 H(R)
    ├── H0(R)
    └── S0(R)
```

3.10 文件通常为：

```text
data-HR-sparse_SPIN0.csr
data-H0R-sparse_SPIN0.csr
data-S0R-sparse_SPIN0.csr
```

3.11 文件通常为：

```text
hrs1_nao.csr
h0rs1_nao.csr
s0r_nao.csr
```

3.10 CSR 没有完整结构头，图生成继续从 `running_scf.log` 读取结构。
3.11 HContainer CSR 内嵌晶格、元素和坐标，接口直接以 CSR 结构为准，并
核对 H、H0、S0 的结构一致性。如果日志中的笛卡尔坐标使用高精度，
晶格矢量却只保留了 6 位有效数字，校验时会在同一算例的 STRU 中查找
完整晶格。只有每个分量舍入后与日志完全一致才使用完整精度。坐标容差
保持不变，3.10 普通 H 对应的训练图仍使用原始日志几何。

图生成不要求额外的 provenance 标记模块，因此已有 3.10 数据可保持原
目录和调用方式不变。必需矩阵必须存在且非空；同一种矩阵同时出现 3.10
和 3.11 两个候选文件时会因歧义而拒绝读取。

## 2. ABACUS 3.11 普通 SCF 输出

用于图数据的 3.11 LCAO INPUT 至少应设置：

```text
calculation  scf
basis_type   lcao
gamma_only   0
nspin        1
out_hsr      1 8
```

`out_hsr` 的第二个值可按需要选 8 或 16 位。当前图接口读取文本 CSR，不
依赖 RapidJSON、CNPY 或可选 JSON/NPZ 导出，因此 RapidJSON CMake 目标
缺失不会阻塞本流程。

SCF 必须真正完成并收敛。接口会从 `running_scf.log` 检查 `Finish Time`、
收敛标记、最终总能和电子迭代数；只写出矩阵但未收敛的 case 不会接受。

## 3. 生成 H0/S0

推荐使用单文件 `abacus_h0`。默认定义与审计后的旧 3.5.3 H0 包一致：

```text
H0 = T + Vnl
S0 = NAO overlap
SCF = 0
diagonalization = 0
```

```bash
cd CASE
/path/to/abacus_h0
```

加局域赝势但仍不做 SCF：

```bash
/path/to/abacus_h0 CASE --with-vl
```

此时 `H0=T+Vnl+Vl`，Vl 直接并入 `h0rs1_nao.csr`，不单独写文件。

单 case 默认使用 Slurm 分配给当前 task 的核数，无需传核数。批量和
跨节点用法、输入契约、失败恢复、部署与源码构建见：

[abacus_H0_export/README_zh.md](abacus_H0_export/README_zh.md)

H0 导出目录只保留源码、旧 3.5.3 源码包和编译教程，不保存编译好的
`abacus_h0`。

## 4. 生成图数据

先查看完整参数：

```bash
conda run -n hamgnn-new --no-capture-output \
  python DFT_interfaces/abacus/graph_data_gen_abacus.py --help
```

单个或多个 case 使用同一入口：

```bash
conda run -n hamgnn-new --no-capture-output \
  python DFT_interfaces/abacus/graph_data_gen_abacus.py \
  --data-dirs /path/cases/0001 /path/cases/0002 \
  --graph-data-folder /path/graphs \
  --output-format lmdb \
  --num-processes 2 \
  --worker-threads 1 \
  --nao-max 27
```

主要参数：

- `--data-dirs`：case 目录；每个目录下必须有 INPUT 和统一的 OUT.ABACUS。
- `--graph-data-folder`：输出目录。
- `--output-format`：`lmdb`、`npz` 或 `both`。
- `--num-processes`：并行 worker 数；0 表示按当前 CPU 亲和范围自动选择。
- `--worker-threads`：每个 worker 内的线程数，默认 1，避免线程过量。
- `--nao-max`：原子轨道 padding 维度，可选 13、15、27、40。
- `--radius-scale`：H0 图边截断半径缩放。
- `--skip-dft-hamiltonian`：不读取普通自洽 H，将 H0 同时作为 H；
  仅用于不需要 DFT 标签的场景。
- `--overwrite`：新结果完整生成后再替换已有完整图输出。

默认 LMDB 输出为：

```text
GRAPH_DIR/
└── graph_data.lmdb/
    ├── data.mdb
    └── lock.mdb
```

图数量保存于 LMDB 的 `num_graphs` 键；启用 `--if-hamnet` 时，附加元数据
写入同一数据库的 `metadata_json` 键。只有全部 case 转换成功后才安装最终
输出，不另外写 `metadata.json` 或 `COMPLETE` 文件。

每个图的 `abacus_matrix_provenance` 保存实际 H、H0、S0 路径和各矩阵
检测到的 3.10/3.11 CSR 格式。程序不主动做哈希或全文件损坏扫描；CSR
在实际解析时发现问题才针对相关输入报错。

### 4.1 从结构直接生成推理图

用第 3 节的独立源码包编译导出器，准备 LCAO 算例及其声明的 NC 赝势和轨道。
要求 `nspin 1`、`gamma_only 0`，不含 SOC 和非共线自旋。以下命令在仓库根目录
的 HamGNN 环境中执行，示例使用 8 核 CPU 及 27 槽基组。

```bash
/path/to/abacus_h0 /path/case --cpus-per-task 8
python DFT_interfaces/abacus/build_fast_h0.py build_ext --inplace
python DFT_interfaces/abacus/graph_data_gen_abacus.py \
  --data-dirs /path/case --graph-data-folder /path/graphs \
  --skip-dft-hamiltonian --fast-h0 --nao-max 27 \
  --num-processes 1 --worker-threads 8 --output-format lmdb
```

- 推理图用 H0 填充 H 字段，总能置零，两者仅作占位。训练图仍需收敛的
  SCF 日志和普通 H。H0 是否包含 Vl 应与所用模型一致。
- 没有 `running_scf.log` 时，保留原始 `INPUT`、`STRU` 和 `OUT.ABACUS`
  下导出器写出的两个普通文件 `h0rs1_nao.csr`、`s0r_nao.csr`，以及完成标记
  `get_H0-v311-strict.json` 和其对应的
  `get_H0-v311-h0lite-provenance/<run-id>/running_h0lite.log`。
  推理优先使用配套归档日志中的物种、轨道数和 UPF 价电子数，电荷仍按 `INPUT` 中的
  `nelec` 和 `nelec_delta` 计算。如果旧归档缺少价电子数，可用同帧
  原始 SCF 日志，或在新目录用 `h0lite-v311-native-fft-20261215` 及以后的版本重新导出。
- 可选的 `--fast-h0` 需要同时使用 `--skip-dft-hamiltonian`。扩展直接从
  3.11 实标量 H0Lite 文本 CSR 写入填充后的 H0/S0 数组，要求 32 位索引、
  行内列号递增、每个平移只出现一次。`--nao-max` 要匹配模型和每个元素的
  轨道布局。省略 `--fast-h0` 即使用 Python 路径，兼容原有 3.10 数据。
- 每个 Python 环境只需编译一次扩展。使用 C++17 编译器（已测试 GCC 10.5）、
  setuptools 和 PyTorch 自带的 pybind11 头文件，无须 CUDA 工具链。
  批处理时应让进程数乘以每进程线程数不超过分配的核数。
  快速模式的 `--num-processes 0` 会按可用 CPU 和 `--worker-threads` 自动分配。

编译后可运行含合成 CSR 的对照测试。

```bash
python -m unittest discover -s DFT_interfaces/abacus/tests -v
```

## 5. H 与 H0 的物理含义

默认 H0：

```text
T + Vnl
```

可选 H0：

```text
T + Vnl + Vl
```

普通自洽 H 还包含由收敛电子密度确定的 Hartree、交换关联以及 INPUT
启用的其他电子态相关项。训练时的差值含义取决于 H0 是否启用 Vl，数据
准备时必须明确区分，不能混用。

## 6. 常见错误

- 缺少 H0/S0：重新运行相应版本的 H0 导出程序，不要复制其他矩阵顶替。
- H/H0/S0 结构不一致：确认三者来自同一 case；3.11 以 CSR 内嵌结构为准。
- 找不到 UPF/轨道：检查 INPUT 的 `pseudo_dir`、`orbital_dir` 与 STRU 声明。
- 已有未标记 H0/S0：程序为防止覆盖来源不明结果会拒绝运行，应先人工
  确认其来源并移出目标目录。
- `torch_scatter` 等导入失败：使用项目的 `hamgnn-new` 环境，而不是基础
  Python 环境。

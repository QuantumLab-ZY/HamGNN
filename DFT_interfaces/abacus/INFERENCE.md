# Predict H(R) from ABACUS structures

[中文使用说明](INFERENCE_zh.md) · [Training and graph datasets](README.md) · [Build H0Lite](abacus_H0_export/README.md)

Use `hamgnn_memory` to run a frozen scalar HamGNN model directly on a case. The H0Lite worker computes H₀ and S₀, packs atom and edge blocks into anonymous memory, and passes the graph to the model. No SCF iteration, diagonalization, CSR export or graph dataset is needed.

| Starting point | Entry point | Persistent output |
| --- | --- | --- |
| Raw ABACUS inputs and a model | `hamgnn_memory` | H(R), edge index, completion record |
| Matching H₀/S₀ files and a model | `hamgnn_from_abacus` | Same three files |
| Python consumer | `HamGNNPredictor.predict_graph` or `predict` | None |
| Need CSR or a training dataset | [Export and graph conversion](README.md) | CSR, LMDB or NPZ as requested |

## Inputs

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

Use a scalar LCAO case with `nspin 1`, `gamma_only 0`, norm-conserving pseudopotentials, no SOC and no noncollinear spin. Supply explicit `LATTICE_VECTORS` and `Direct` or `Cartesian` positions in `ATOMIC_SPECIES` order. Paths in `stru_file`, `pseudo_dir` and `orbital_dir` are relative to the case directory unless absolute. Real-space H₀ and S₀ do not require `KPT`.

Provide a matching configuration and checkpoint for an ABACUS Hamiltonian model using an external graph. Elements and atom counts come from the case. The model specifies `nao_max` (13, 15, 27 or 40). The bridge checks shell counts and padded orbital slots. Verify that the checkpoint covers the elements, pseudopotentials and basis in the case. There is no automatic model selection.

Use the **external** graph radius factor from training (`--radius-scale`, default 1.0). The default operator is `T+Vnl`. Set `--h0-operator T+Vnl+Vl` only if the training reference includes the local ionic potential. Use a single thread on both paths for bitwise checks of optional Vl, as parallel reductions can differ in their last digits. S₀ is the NAO overlap.

## Run a case

[Build the bundled source archive](abacus_H0_export/README.md) with its documented C++17, CMake and oneMKL dependencies. Rebuild older CSR-only executables. The memory interface uses Linux `memfd_create` and Unix file descriptor passing. It does not require the optional `_fast_h0` reader.

Run from the repository root in the checkpoint's Python environment. This example assumes eight allocated CPU cores and an external radius factor of 1.0.

```bash
export HAMGNN_H0_MEMORY=/path/to/abacus-h0lite-v311_source/bin/abacus_h0
"$HAMGNN_H0_MEMORY" --version
python -m DFT_interfaces.abacus.hamgnn_memory \
  --config model/config.yaml --checkpoint model/model.ckpt \
  --data-dirs cases/0001 --device cpu --threads 8 \
  --radius-scale 1.0 --output-dir predictions
```

Alternatively, pass `--executable /path/to/abacus_h0`. Select a different model checkout with `--hamgnn-root` or `HAMGNN_ROOT`. The converter defaults to the directory containing these scripts. If providing `--interface-dir` or `HAMGNN_ABACUS_INTERFACE`, point it at the matching `DFT_interfaces/abacus` directory.

**Older checkpoints.** For example, an earlier 13-slot Si model lacks the `4e` features required by the current builder. If you see `Insufficient node feature irreps`, run in the training environment with `--hamgnn-root /path/to/training-checkout`. For models trained with a custom builder, specify the trusted original function as `--builder module:function`. Keep the original feature and orbital settings. Start a new Python process to switch model implementations.

The default loader uses weights-only deserialization. Only pass `--trusted-checkpoint` for a trusted training checkpoint that needs full deserialization. Both modes require a strict parameter match. The bridge disables reference-dependent energy alignment and band calculations, and preserves the model's `add_H0` setting. Do not add H₀ again if the model already includes it.

## Trajectories

```bash
printf '%s\n' cases/0001 cases/0002 > frames.txt
python -m DFT_interfaces.abacus.hamgnn_memory \
  --config model/config.yaml --checkpoint model/model.ckpt \
  --case-list frames.txt --device cuda --threads 8 --prefetch \
  --radius-scale 1.0 --output-dir trajectory --resume
```

List one case per line. Relative paths start at the list file's directory. An entry can also point to the structure declared by a sibling `INPUT` file. Case directory names must be unique in a batch.

- Use the default sequential worker when the next geometry depends on the previous prediction. It reuses compatible orbitals and two-center tables. Each call rebuilds the geometry, neighbors, projectors, H₀ and S₀. `--oneshot` starts a new worker per case while retaining the model.
- For an existing trajectory, `--prefetch` prepares one frame ahead and preserves order. It requires CUDA and at least two CPU cores. With eight cores, the worker uses seven and foreground PyTorch uses one. It is incompatible with `--oneshot`.
- `--resume` checks the recorded inputs, model, executable, dependencies and output files before reusing a completed directory. File identity relies on paths, sizes and modification times. Avoid preserving both size and timestamp when replacing files. Conflicting outputs are left intact.
- The worker uses temporary inputs and logs under `/tmp`, cleaned up after each case. Raw case directories stay unchanged.

## Results

Each case publishes a directory such as `predictions/0001/` only after the files are complete.

| File | Contents |
| --- | --- |
| `prediction_hamiltonian.npy` | Hartree, shape `(N + E, nao_max²)`. The first N rows are onsite blocks followed by E edge blocks. Each padded block is flattened in row-major order. |
| `edges.npy` | Shape `(E, 5)`. Zero-based atom indices `i, j` and integer lattice translation `Rx, Ry, Rz`. Edge k maps to row `N+k` of H. |
| `complete.json` | Atomic numbers `z`, active orbital slots by element in `basis`, model and input records, units, shape and run details. |

The net charge follows UPF valences and `nelec` or `nelec_delta` in `INPUT`, with positive charge for holes. A change in charge alone requires a model trained to use that information.

## Python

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

Use `H, S = model.predict("cases/0001")` for two tensors with matching rows. Iterate over `model.predict_many(cases)` for `(case, H, graph)` tuples. To enable prefetch in Python, select CUDA, set `torch.set_num_threads(1)` and pass `prefetch=True`. Each CPU graph retains its own storage after the next call or worker shutdown. Release consumed graphs during long trajectories.

## With an existing H₀/S₀ export

Keep the original `INPUT`, `STRU`, genuine H₀/S₀ files and corresponding log in the case layout. For 3.11 H0Lite, retain the completion marker and archived log. For legacy 3.10 matrices, keep the same-frame SCF log because the files lack geometry headers. Ordinary self-consistent H/S cannot substitute for H₀/S₀.

```bash
python -m DFT_interfaces.abacus.hamgnn_from_abacus \
  --config model/config.yaml --checkpoint model/model.ckpt \
  --data-dirs exported/0001 --reader auto --threads 8 \
  --radius-scale 1.0 --output-dir from_csr
```

`--reader auto` uses the [optional C++ reader](README.md) for 3.11 when available. Set `--reader python` or `--reader fast` to choose explicitly. The special case with only `STRU` and genuine 3.11 H₀/S₀, without `INPUT` or logs, requires standard orbital filenames, the fast reader and an explicit net charge (e.g. `--reader fast --bare-charge 0`). Verify the operator and provenance yourself in this mode.

Run `python -m unittest discover -s DFT_interfaces/abacus/tests -v`. To include a real-case comparison, set `HAMGNN_H0_MEMORY` and point `HAMGNN_TEST_CASE` at a directory with original inputs and their fresh H0Lite export. Set `HAMGNN_TEST_NAO_MAX`, `HAMGNN_TEST_RADIUS_SCALE` and `HAMGNN_TEST_H0_OPERATOR` to match it. Defaults are 27, 1.0 and `T+Vnl`.

# ABACUS interface

[中文使用说明](README_zh.md) · [从结构直接预测 H(R)](INFERENCE_zh.md)

**[Predict H(R) directly from structures](INFERENCE.md)** with `hamgnn_memory`.
It takes ABACUS inputs, pseudopotentials, orbitals and a matching model,
passing H₀, S₀ and the graph in memory. For an existing H₀/S₀ export use
`hamgnn_from_abacus`. The inference guide includes CLI and Python examples,
trajectory prefetch, resume checks and matrix layout.

This interface accepts both legacy ABACUS 3.10 sparse matrices and the
HContainer CSR format introduced in ABACUS 3.11. Matrix payloads are streamed
per Bravais vector and validated for dimensions, NNZ counts, CSR row pointers,
finite values, and single-geometry ownership.

Both versions use the same graph-generator CLI. A legacy ordinary H keeps the
historical geometry source, `running_scf.log`. When the ordinary H is a 3.11
HContainer CSR, its embedded lattice, species/counts, and direct coordinates
are authoritative. Training uses the SCF log for energy, orbitals and
pseudopotential valences. Inference can also use a fresh H0Lite export alone.

## Matrix files

Ordinary SCF Hamiltonians are resolved from exactly one of:

- ABACUS 3.10: `data-HR-sparse_SPIN0.csr`
- ABACUS 3.11: `hrs1_nao.csr` (or one geometry-indexed `hrs1g*_nao.csr`)

H0/S0 are resolved directly from the corresponding versioned filenames:

- ABACUS 3.10: `data-H0R-sparse_SPIN0.csr` and
  `data-S0R-sparse_SPIN0.csr`
- ABACUS 3.11: `h0rs1_nao.csr` and `s0r_nao.csr`

When required, ordinary H must be located with H0/S0 in the same case `OUT.ABACUS`
directory. Separate SCF and H0 roots are not supported. If both generations of
one required matrix are present, the input is ambiguous and is rejected.

The graph reader deliberately does not require an additional provenance-marker
module, so existing 3.10 datasets keep working unchanged. It requires selected
files to exist and be non-empty, then validates CSR structure while actually
reading it. Appended multi-ionic-step CSR files and missing or ambiguous
matrices fail closed. Ordinary H/S are never substituted for H0/S0.

Generate ABACUS 3.11 H0/S0 with
[`abacus_H0_export/README.md`](abacus_H0_export/README.md).
The preferred exporter is one self-contained `abacus_h0` ELF. It needs no
Python, Conda, MPI, oneMKL installation, or full ABACUS driver on the target.

## Graph generation

Pass every case root explicitly; material-specific defaults are not embedded:

```bash
python DFT_interfaces/abacus/graph_data_gen_abacus.py \
  --data-dirs /path/cases/0001 /path/cases/0002 \
  --graph-data-folder /path/graphs \
  --output-format lmdb \
  --nao-max 13 \
  --num-processes 8 \
  --worker-threads 1
```

Each training case must contain `INPUT` plus one `OUT.ABACUS` holding the
completed `running_scf.log`, ordinary H, and matching H0/S0 outputs.

No version flag is needed: `data-HR-sparse_SPIN0.csr` selects the legacy 3.10
geometry path, while `hrs1_nao.csr` (or one unambiguous `hrs1g*_nao.csr`)
selects the 3.11 CSR geometry path. All additional 3.11 H0/S0 headers are
checked against that selected structure. The graph's
`abacus_matrix_provenance` records both `structure` and `structure_format`.

The generator supports `--nao-max 13`, `15`, `27`, or `40`, NPZ, LMDB, or
both, and an explicit `--skip-dft-hamiltonian` mode. Final outputs are staged
under temporary names and installed only when every requested case succeeds.
Existing final output is preserved unless `--overwrite` is supplied; even with
that flag it is replaced only after the new conversion completes.

Hamiltonian entries are converted from Rydberg to Hartree, overlap is
dimensionless, positions and cells remain in Bohr, and ABACUS log total energy
is stored in eV. Each graph carries the selected matrix paths and detected CSR
formats in `abacus_matrix_provenance`. Charge labels use the pseudopotential valence
counts printed by ABACUS rather than periodic-table guesses; positive values
mean holes and negative values mean added electrons.

Current H0 export and graph generation cover scalar `nspin=1`, non-SOC
targets only.

## Export CSR and build an inference dataset without SCF

Use the [standalone H0Lite build](abacus_H0_export/README.md) with an LCAO
case, its declared NC pseudopotentials and orbitals, and `gamma_only 0`.
Run these commands from the repository root in the HamGNN environment.
The example uses one eight-CPU allocation and a 27-slot basis.

```bash
/path/to/abacus_h0 /path/case --cpus-per-task 8
python DFT_interfaces/abacus/build_fast_h0.py build_ext --inplace
python DFT_interfaces/abacus/graph_data_gen_abacus.py \
  --data-dirs /path/case --graph-data-folder /path/graphs \
  --skip-dft-hamiltonian --fast-h0 --nao-max 27 \
  --num-processes 1 --worker-threads 8 --output-format lmdb
```

- `--skip-dft-hamiltonian` puts H0 in the H fields and sets total energy to
  zero. These are inference placeholders. Training still requires ordinary
  H and its converged SCF log. Use the same H0 definition as the model
  (default T + Vnl, optionally `--with-vl` during export).
- With no `running_scf.log`, keep the original `INPUT`, `STRU`, both regular
  H0Lite CSR files, `get_H0-v311-strict.json` and its local
  `get_H0-v311-h0lite-provenance/<run-id>/running_h0lite.log`. The completed
  export is preferred for species, orbital counts and UPF valences. Charge still
  follows `nelec` and `nelec_delta` in `INPUT`. Older exports may lack
  valences. Use their matching SCF log or regenerate in a fresh case with
  revision `h0lite-v311-native-fft-20261215` or later.
- For Cartesian logs with six-digit lattice vectors the consistency check
  can use the full-precision vectors from the case's STRU, provided every
  component rounds back to the logged value. The position tolerance and
  the geometry used in the graph stay unchanged.
- `--fast-h0` is optional and requires `--skip-dft-hamiltonian`. It accepts
  real scalar 3.11 H0Lite text CSR with 32-bit indices, ordered columns and
  unique translations. It maps both files and packs the padded H0/S0 rows
  directly. Omit it to use the Python converter, including for legacy files.
  Choose `--nao-max` to match the model's orbital layout for every element.
- Build once per Python environment using a C++17 compiler (tested with GCC
  10.5), setuptools and the pybind11 headers included in PyTorch. No CUDA
  toolchain is required. For multiple cases keep workers × threads within the
  CPU allocation. With `--fast-h0 --num-processes 0` the automatic process
  count accounts for `--worker-threads`.

Run the synthetic differential tests after building the reader.

```bash
python -m unittest discover -s DFT_interfaces/abacus/tests -v
```

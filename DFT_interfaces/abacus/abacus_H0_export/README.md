# ABACUS 3.11 H0Lite exporter

See [README_zh.md](README_zh.md) for the complete Chinese user and build guide.

Download `abacus-h0lite-v311_source.tar.gz` from this directory. It contains
the already-patched H0Lite sources, required ABACUS source/header dependencies,
standalone CMake build, build script, and licenses. No separate ABACUS download
or patch application is needed. The legacy
`abacus-postprocess-v353_source.tar.gz` archive is retained. The loose patch is
only for maintaining a full ABACUS developer checkout.

Build prerequisites are x86_64 Linux, GCC 9+ (10.2+ recommended), CMake 3.20+,
GNU Make, binutils, `file`, GCC static runtimes (`libstdc++`, `libgcc`,
`libgomp.a`), and oneMKL static development libraries (2023.2 recommended).
Set `MKLROOT` to that oneMKL installation. Once dependencies are installed,
the build needs no network, Python, Conda, MPI, or full ABACUS installation.
The installation must also supply `license.txt` and `third-party-programs.txt`.
The build finds them beside the actual linked MKL library, including unified
oneAPI symlinks. For a nonstandard layout, set `H0LITE_MKL_LICENSE_DIR` to the
licensing directory from that exact installation; another version's notices
are not a substitute.

Extract outside the repository and build on allocated compute resources:

```bash
tar -xzf abacus-h0lite-v311_source.tar.gz
cd abacus-h0lite-v311_source
export MKLROOT=/path/to/oneapi/mkl/2023.2.0
BUILD_CPUS=8 bash ./build_h0lite_single.sh
./bin/abacus_h0 --version
```

The script uses `SLURM_CPUS_PER_TASK` when set, otherwise `BUILD_CPUS` (default
1). The build directory is `build-h0lite-single/`; the runtime file is
`bin/abacus_h0`. Binary redistribution also requires matching source and
license materials; see [NOTICE.md](NOTICE.md). The original
`SOURCE_DIR BUILD_DIR OUTPUT_FILE` arguments
remain supported. Edit the bundled sources and rerun to rebuild; register new
translation units in `cmake/Sources.cmake`. See `SOURCE_INFO.md` in the archive
for source provenance. Build on a glibc baseline no newer than the target
machine; CentOS 7 compatibility requires building on glibc 2.17.

Load a GCC module as well as oneMKL: loading oneAPI alone does not select a
newer `g++`. The script checks GCC before configuring and passes its absolute
path to CMake. On a compiler change it preserves the old CMake cache and
compiler metadata in `BUILD_DIR/compiler-cache-backup.XXXXXX/` and configures
again. Rerun the same command after loading GCC 9+; manual cache deletion is
not required. CMake arguments are kept in a nonempty array so the standalone
build also works under Bash 4.2 with `set -u`. The Chinese guide includes the
current mgt module commands.

`abacus_h0` is a single-file, MPI-free x86_64 Linux executable derived from
ABACUS 3.11. It reads an ordinary LCAO SCF case but evaluates only
`H0=T+Vnl` and `S0`; `--with-vl` changes H0 to `T+Vnl+Vl`. It runs no SCF
iteration and no diagonalization.

### Direct inference without matrix files

The same executable also provides a private worker for the HamGNN
`DFT_interfaces/abacus/hamgnn_memory.py` client. Set `HAMGNN_H0_MEMORY`
to the absolute path of the binary built above. Run the Python client in
the model environment. It handles worker startup, frame boundaries and
shutdown. Linux `memfd_create` and local Unix descriptor passing are required
for this mode. Each graph owns its allocation. No H0/S0 or graph files
are created. The normal export commands below continue to write CSR.
Details and examples are in the parent ABACUS interface guide.

### FFT default and compatibility

`h0lite-v311-memory-20261216-r3` uses the native ABACUS 3.11 FFT two-center
tables and native nonlocal projector couplings. This follows the FFT route
enabled by default in CMake (`ENABLE_FFT_TWO_CENTER=ON`) in the ABACUS 3.5.3
exporter shipped with HamGNN since its [September 2025 update](https://github.com/QuantumLab-ZY/HamGNN/commit/65b16478aa867225eaff661bf4add4b8e2ceb4ac).
The previous H0Lite Simpson mode reproduced the archive's Makefile build,
which uses finite-k tables. At 100 Ry and `lcao_dk=0.01`, that route stops at
10.04 bohr⁻¹. For the tested Si basis, the omitted tail accounted for about
80 meV of the onsite d-orbital kinetic energy.

In three Si143 geometries with 1,859 orbitals each, both H0 and S0 matched the
older CMake FFT build element by element across all 27 real-space blocks at
export precision. This comparison covers the tested Si orbitals and
pseudopotential. ABACUS 3.11 uses the full native nonlocal projector
couplings, so results can differ for pseudopotentials with off-diagonal
projector couplings. A separate Ti₂O₄ case verified that `--with-vl` adds to H0
and leaves S0 unchanged.

The completion marker identifies `ABACUS-3.11-H0Lite-native-fft-v4` and rejects
earlier generator identities. Export to a fresh case/output directory when
switching generators. The archive builds with GCC 10.5.0, CMake 3.31.7 and
static oneMKL 2024.2. Runtime tests passed with only basic glibc libraries
dynamically linked.

### Parallel matrix construction and output

The December 2026 update reuses radial integrals and solid harmonics for
the same table, species pair and displacement. It computes each orbital
projection once per neighboring image and shares it across matrix rows.
Storage follows the input basis and projector counts. Off-diagonal
couplings and their original accumulation order are preserved.

The writer formats translations in parallel and emits them in the original
order, including empty blocks. It keeps entries with `abs(value) > 1e-10`.
At the default precision of 8, compilers with 128-bit integers can round
common binary64 values directly. Other values and precisions from 1 through 17 use
standard scientific formatting. Other precision settings or non-default
rounding modes use the original 3.11 writer. The INPUT keys `out_hsr` and
`out_mat_hs2` retain their existing semantics. Use a fresh output directory
when timing the update, as completed cases with a matching v4 marker can be reused.

The two-center cache is enabled in the standalone package only. The full
ABACUS developer patch leaves the shared DFT integrator unchanged.

For graph construction without an SCF log, new exports record one UPF
`valence electrons` value per species in STRU order in the archived `running_h0lite.log`.

### Running the exporter

The 3.10 output-only keys `out_interval` and `out_bandgap` are not
registered in 3.11. H0Lite skips them in its effective input, records
their names in the completion marker and keeps the original INPUT intact.

```bash
cd CASE
/path/to/abacus_h0

/path/to/abacus_h0 CASE --with-vl

/path/to/abacus_h0 --case-list cases.txt --tasks 8 --cpus-per-task 4
```

For one case, the CPU count defaults to `SLURM_CPUS_PER_TASK`, or the CPUs
available to the process outside Slurm. In a Slurm multi-task or array launch,
the case list is sharded automatically before each node runs its local dynamic
case queue.

The local queue sets thread counts but does not assign disjoint CPU masks to
children. For batch execution, use `OMP_PROC_BIND=FALSE` and unset `OMP_PLACES`,
`GOMP_CPU_AFFINITY` and `KMP_AFFINITY`; retain Slurm's rank CPU binding.
Forcing `OMP_PROC_BIND=close` with `OMP_PLACES=cores` can make all children
contend for the same cores despite a larger Slurm allocation.

The runtime artifact is one `abacus_h0` file; do not commit that generated ELF
back into this source directory.

## Licensing

H0Lite is modified ABACUS, not an official upstream release. Full GPLv3 and
LGPLv3 texts are provided in `COPYING` and `COPYING.LESSER`, with attribution,
modification dates and redistribution guidance in [NOTICE.md](NOTICE.md).
`--license` also embeds the actual build's oneMKL license/third-party notices,
the GCC Runtime Library Exception, and retained third-party attribution.
One-file execution does not waive corresponding-source obligations: provide
the exact modified sources and build scripts for a distributed binary, for
example alongside it at the same download location. Sources need not be
installed on the execution node.

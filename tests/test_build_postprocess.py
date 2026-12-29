"""Building openmx_postprocess from the installed sources, and its options.

The tests that compile need GCC, OpenMPI and the libraries named in the README
and take several minutes. Select them with ``pytest -m native``. The ones that
also run OpenMX need its database: set ``OPENMX_DATA_PATH`` to ``DFT_DATA19``.
"""

import json
import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from DFT_interfaces.openmx import build_postprocess
from DFT_interfaces.openmx.build_postprocess import BuildOptions, build

DATA = os.environ.get("OPENMX_DATA_PATH")
native = pytest.mark.native


def make(*arguments):
    completed = subprocess.run(
        ["make", "-n", *arguments],
        cwd=build_postprocess.SOURCES,
        capture_output=True,
        text=True,
    )
    return completed.returncode, completed.stdout + completed.stderr


def command(output, target):
    """The command that compiles or links *target*."""
    pattern = rf"^\S.*(?:-c {re.escape(target)}(?: -o \S+)?|-o {re.escape(target)})$"
    return re.findall(pattern, output, flags=re.MULTILINE)


def test_a_plain_make_uses_none_of_the_options():
    code, output = make("-B")
    assert code == 0
    assert command(output, "openmx_postprocess") and command(output, "read_openmx")
    assert not command(output, "openmx_postprocess_nabla")
    assert "HAMGNN" not in output
    assert "mpiicc" in command(output, "openmx.c")[0]
    assert "OpenMP" not in output and "Dump_Nabla" not in output


@pytest.mark.parametrize("nabla", ["original", "openmp"])
def test_only_the_nabla_program_exports(nabla):
    code, output = make(
        "-B", "openmx_postprocess", "openmx_postprocess_nabla", f"NABLA={nabla}"
    )
    assert code == 0
    plain, export = command(output, "openmx.c")
    assert "-DHAMGNN_EXPORT_NABLA" not in plain
    assert "-DHAMGNN_EXPORT_NABLA" in export and export.endswith("openmx_nabla.o")
    (link,) = command(output, "openmx_postprocess_nabla")
    assert " openmx.o" not in link and "openmx_nabla.o" in link
    assert ("NablaMatrixElements_OpenMP.o" in link) == (nabla == "openmp")
    assert (" NabraMatrixElements.o" in link) == (nabla == "original")
    (link,) = command(output, "openmx_postprocess")
    assert "Dump_NablaMatrixElements.o" not in link and "OpenMP" not in link


@pytest.mark.parametrize("setting", ["TOOLCHAIN=intle", "NABLA=fast"])
def test_misspelt_settings_are_errors(setting):
    code, output = make(setting)
    assert code != 0 and "Unknown" in output


def fake_build(monkeypatch):
    """Replace make's compilation; return the calls it would have made."""
    calls = []
    run = subprocess.run

    def fake(arguments, **kwargs):
        if arguments[:3] != ["make", "-s", "-j1"]:
            return run(arguments, **kwargs)
        calls.append(arguments[3:])
        for name in ("openmx_postprocess", "openmx_postprocess_nabla", "read_openmx"):
            (Path(kwargs["cwd"]) / name).write_text(f"{name} {arguments}")
        return subprocess.CompletedProcess(arguments, 0)

    monkeypatch.setattr(build_postprocess.subprocess, "run", fake)
    return calls


def test_programs_are_kept_only_for_the_same_build(tmp_path, monkeypatch):
    calls = fake_build(monkeypatch)
    locations = tmp_path / "prefix", tmp_path / "build"
    options = BuildOptions(toolchain="gnu", nabla="openmp")
    programs = build(*locations, options)
    assert set(programs) == set(options.programs) and len(calls) == 1
    assert not list((tmp_path / "build").iterdir())
    build(*locations, options)
    assert len(calls) == 1
    build(*locations, BuildOptions(toolchain="gnu", nabla="original"))
    assert len(calls) == 2 and "NABLA=original" in calls[-1]
    programs["openmx_postprocess"].write_text("another program")
    build(*locations, BuildOptions(toolchain="gnu", nabla="original"))
    assert len(calls) == 3
    monkeypatch.setattr(build_postprocess, "source_fingerprint", lambda: "changed")
    build(*locations, BuildOptions(toolchain="gnu", nabla="original"))
    assert len(calls) == 4
    monkeypatch.setattr(
        build_postprocess, "installed_revision", lambda: {"commit": "changed"}
    )
    build(*locations, BuildOptions(toolchain="gnu", nabla="original"))
    assert len(calls) == 5


def test_a_failed_build_leaves_no_receipt(tmp_path, monkeypatch):
    fake_build(monkeypatch)
    locations = tmp_path / "prefix", tmp_path / "build"
    build(*locations)
    monkeypatch.setattr(build_postprocess, "source_fingerprint", lambda: "changed")
    with pytest.raises(subprocess.CalledProcessError):
        monkeypatch.setattr(
            build_postprocess.subprocess, "run", failing(subprocess.run)
        )
        build(*locations)
    assert not (tmp_path / "prefix/bin" / build_postprocess.RECEIPT).exists()


def failing(run):
    def fail(arguments, **kwargs):
        if arguments[:3] == ["make", "-s", "-j1"]:
            raise subprocess.CalledProcessError(2, arguments)
        return run(arguments, **kwargs)

    return fail


@pytest.mark.parametrize("inside", ["prefix", "build"])
def test_nothing_is_built_inside_the_package(tmp_path, inside):
    locations = {"prefix": tmp_path / "a", "build": tmp_path / "b"}
    locations[inside] = build_postprocess.SOURCES / "new"
    with pytest.raises(ValueError, match="outside"):
        build(locations["prefix"], locations["build"])


# ------------------------------------------------------------------- native


GNU = dict(toolchain="gnu", phase_timings=True)
VARIANTS = {
    "original": BuildOptions(**GNU, nabla="original"),
    "openmp": BuildOptions(**GNU, nabla="openmp", skip_unused_integrals=True),
}
#: Zinc-blende BN: two species, small basis.
INPUT = """
System.CurrrentDirectory ./
System.Name bn
DATA.PATH {data}
level.of.stdout 1
level.of.fileout 0
HS.fileout on
Species.Number 2
<Definition.of.Atomic.Species
B B7.0-s2p2d1 B_PBE19
N N6.0-s2p2d1 N_PBE19
Definition.of.Atomic.Species>
Atoms.Number 2
Atoms.SpeciesAndCoordinates.Unit FRAC
<Atoms.SpeciesAndCoordinates
1 B 0.00 0.00 0.00 1.5 1.5
2 N 0.26 0.25 0.24 2.5 2.5
Atoms.SpeciesAndCoordinates>
Atoms.UnitVectors.Unit Ang
<Atoms.UnitVectors
0.0 1.8 1.8
1.8 0.0 1.8
1.8 1.8 0.0
Atoms.UnitVectors>
scf.XcType GGA-PBE
scf.SpinPolarization off
scf.EigenvalueSolver Band
scf.Kgrid 1 1 1
scf.energycutoff 100
scf.maxIter 1
"""


@pytest.fixture(scope="session")
def programs(tmp_path_factory):
    if shutil.which("mpicc") is None or shutil.which("mpifort") is None:
        pytest.skip("needs OpenMPI compilers")
    root = tmp_path_factory.mktemp("programs")
    return {
        name: build(root / name, root / "build", options)
        for name, options in VARIANTS.items()
    }


@native
def test_variants_build(programs):
    for built in programs.values():
        for path in built.values():
            linked = subprocess.run(["ldd", path], capture_output=True, text=True)
            assert "not found" not in linked.stdout


def execute(program, directory, threads):
    directory.mkdir()
    (directory / "openmx.dat").write_text(INPUT.format(data=DATA))
    completed = subprocess.run(
        # OpenMX takes the number of threads from -nt, not from OMP_NUM_THREADS.
        ["mpirun", "--oversubscribe", "--bind-to", "none", "-np", "1"]
        + [str(program), "openmx.dat", "-nt", str(threads)],
        cwd=directory,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout[-2000:] + completed.stderr
    return completed.stdout


def read_nabla(path):
    """Keys, gradients (as bytes) and overlaps of every record."""
    content = path.read_bytes()
    magic, version, atoms, records = struct.unpack_from("=8siiq", content)
    assert magic.rstrip(b"\0") == b"NABLA2" and version == 2 and atoms == 2
    record = struct.Struct("=7i3dd")
    assert len(content) == 24 + records * record.size and records > 0
    rows = list(record.iter_unpack(content[24:]))
    return [r[:7] for r in rows], [r[7:10] for r in rows], [r[10] for r in rows]


@native
@pytest.mark.skipif(not DATA, reason="OPENMX_DATA_PATH is not set")
def test_all_variants_write_the_same_matrices(programs, tmp_path):
    reference = None
    for name, threads in (("original", 1), ("openmp", 1), ("openmp", 3)):
        directory = tmp_path / f"{name}-{threads}"
        output = execute(programs[name]["openmx_postprocess_nabla"], directory, threads)
        timed = [
            json.loads(line.split(" ", 1)[1])["phase"]
            for line in output.splitlines()
            if line.startswith("HAMGNN_PHASE ")
        ]
        assert timed == ["orbital_grid", "gradient", "gradient_export", "scfout"]
        if name == "openmp":
            assert f'"omp_max_threads":{threads}' in output
        result = read_nabla(directory / "nabla.bin")
        if reference is None:
            reference = result
        assert result[:2] == reference[:2]
        # OpenMX perturbs the overlap at random by about 1e-13.
        assert max(abs(a - b) for a, b in zip(result[2], reference[2])) < 1e-11


@native
@pytest.mark.skipif(not DATA, reason="OPENMX_DATA_PATH is not set")
def test_the_plain_program_does_not_export(programs, tmp_path):
    directory = tmp_path / "plain"
    execute(programs["openmp"]["openmx_postprocess"], directory, 2)
    assert (directory / "overlap.scfout").is_file()
    assert not (directory / "nabla.bin").exists()

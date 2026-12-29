"""Build ``openmx_postprocess`` and ``read_openmx`` from the installed sources.

``python -m DFT_interfaces.openmx.build_postprocess --prefix DIR --build-dir DIR``
copies the sources that come with this package to the build directory, runs
``make`` there and installs the programs in ``DIR/bin``. Without further options
this is a plain ``make`` with the compilers set in the makefile. It needs no
source checkout, and nothing is built when the package is installed.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

SOURCES = Path(__file__).resolve().parent / "openmx_postprocess"
#: What a build needs; ``setup.py`` packages the same files.
SOURCE_PATTERNS = (
    "makefile",
    "*.c",
    "*.h",
    "*.f90",
    "elpa-2018.05.001/*.F90",
    "elpa-2018.05.001/*.h",
)
RECEIPT = "openmx_postprocess.json"
ELPA_INCLUDE = "-I./elpa-2018.05.001"


@dataclass(frozen=True)
class BuildOptions:
    """What to build; see the makefile for the meaning of each setting."""

    #: ``"gnu"``, or None for the settings in the makefile.
    toolchain: Optional[str] = None
    cc: Optional[str] = None
    fc: Optional[str] = None
    lib: Optional[str] = None
    #: Also build ``openmx_postprocess_nabla``, with ``"original"`` or
    #: ``"openmp"`` gradients.
    nabla: Optional[str] = None
    skip_unused_integrals: bool = False
    phase_timings: bool = False

    def __post_init__(self):
        if self.toolchain not in (None, "gnu"):
            raise ValueError(f"Unknown toolchain: {self.toolchain!r}")
        if self.nabla not in (None, "original", "openmp"):
            raise ValueError(f"Unknown gradient integration: {self.nabla!r}")

    @property
    def programs(self):
        nabla = ("openmx_postprocess_nabla",) if self.nabla else ()
        return ("openmx_postprocess", *nabla, "read_openmx")

    def make_arguments(self):
        targets = [name for name in self.programs if name != "read_openmx"]
        variables = {"TOOLCHAIN": self.toolchain, "NABLA": self.nabla, "LIB": self.lib}
        # Given on make's command line, these replace the makefile's additions.
        if self.cc:
            variables["CC"] = f"{self.cc} {ELPA_INCLUDE}"
        if self.fc:
            variables["FC"] = f"{self.fc} {ELPA_INCLUDE}"
        if self.skip_unused_integrals:
            variables["SKIP_UNUSED_INTEGRALS"] = "1"
        if self.phase_timings:
            variables["PHASE_TIMINGS"] = "1"
        return targets + [f"{key}={value}" for key, value in variables.items() if value]


def source_files():
    """The files that a build copies."""
    files = [sorted(SOURCES.glob(pattern)) for pattern in SOURCE_PATTERNS]
    if not all(files):
        raise FileNotFoundError(
            f"The openmx_postprocess sources are missing or incomplete: {SOURCES}"
        )
    return [path for group in files for path in group]


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_fingerprint():
    """Identifies the installed sources, including how they are built."""
    digest = hashlib.sha256()
    for path in (*source_files(), Path(__file__).resolve()):
        name = path.relative_to(SOURCES.parent).as_posix()
        digest.update(name.encode() + b"\0" + bytes.fromhex(_sha256(path)))
    return digest.hexdigest()


def installed_revision():
    """Version and, if installed from Git, commit of the HamGNN package."""
    try:
        distribution = importlib.metadata.distribution("HamGNN")
    except importlib.metadata.PackageNotFoundError:
        return {"version": None, "commit": None}
    origin = json.loads(distribution.read_text("direct_url.json") or "{}")
    return {
        "version": distribution.version,
        "commit": origin.get("vcs_info", {}).get("commit_id"),
    }


def _compiler(command):
    """First line of the compiler's ``--version``, or None if it does not say."""
    try:
        completed = subprocess.run(
            [command.split()[0], "--version"], capture_output=True, text=True
        )
    except OSError:
        return None
    return (completed.stdout.splitlines() or [None])[0]


def _make_variable(name, arguments):
    """The value *name* has in the makefile with these arguments."""
    completed = subprocess.run(
        ["make", "-s", "-f", "makefile", "-f", "-", "print-value", *arguments],
        input=f"print-value:\n\t@echo '$({name})'\n",
        cwd=SOURCES,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def build(prefix, build_dir, options=BuildOptions(), *, force=False):
    """Install the programs in ``prefix/bin``; return their paths by name.

    Programs that a previous call built from the same HamGNN commit and sources,
    with the same options and compilers, are kept.
    """
    prefix, build_dir = Path(prefix).resolve(), Path(build_dir).resolve()
    for first, second in ((prefix, build_dir), (build_dir, prefix)):
        if first == second or first in second.parents:
            raise ValueError("The prefix and build directories must be separate")
    for location in (prefix, build_dir):
        if location == SOURCES or SOURCES in location.parents:
            raise ValueError("Build outside the installed sources")
    bin_dir = prefix / "bin"
    receipt = bin_dir / RECEIPT
    arguments = options.make_arguments()
    variables = [item for item in arguments if "=" in item]
    identity = {
        "hamgnn": installed_revision(),
        "source_sha256": source_fingerprint(),
        "options": asdict(options),
        "compilers": {
            name: _compiler(_make_variable(name, variables)) for name in ("CC", "FC")
        },
    }
    programs = {name: bin_dir / name for name in options.programs}
    if not force and receipt.is_file():
        previous = json.loads(receipt.read_text())
        installed = previous.pop("programs", {})
        if previous == identity and all(
            path.is_file() and installed.get(name) == _sha256(path)
            for name, path in programs.items()
        ):
            return programs
    build_dir.mkdir(parents=True, exist_ok=True)
    bin_dir.mkdir(parents=True, exist_ok=True)
    receipt.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="openmx-", dir=build_dir) as temporary:
        work = Path(temporary)
        for path in source_files():
            target = work / path.relative_to(SOURCES)
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(path, target)
        # The Fortran modules' rules do not declare what they depend on.
        subprocess.run(["make", "-s", "-j1", *arguments], cwd=work, check=True)
        for name, path in programs.items():
            staged = bin_dir / f".{name}.new"
            shutil.copy2(work / name, staged)
            staged.chmod(0o755)
            os.replace(staged, path)
    identity["programs"] = {name: _sha256(path) for name, path in programs.items()}
    receipt.write_text(json.dumps(identity, indent=2) + "\n")
    return programs


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="build_openmx_postprocess", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument("--prefix", required=True, help="programs go to PREFIX/bin")
    parser.add_argument("--build-dir", required=True, help="for temporary files")
    parser.add_argument(
        "--toolchain",
        choices=("gnu",),
        help="GCC and OpenMPI with system libraries (default: as in the makefile)",
    )
    parser.add_argument("--cc", help="C compiler with its flags")
    parser.add_argument("--fc", help="Fortran compiler with its flags")
    parser.add_argument("--lib", help="libraries to link")
    parser.add_argument(
        "--nabla",
        choices=("original", "openmp"),
        help="also build openmx_postprocess_nabla, which writes nabla.bin",
    )
    parser.add_argument(
        "--skip-unused-integrals",
        action="store_true",
        help="leave out position and momentum integrals that HamGNN does not read",
    )
    parser.add_argument(
        "--phase-timings", action="store_true", help="print wall times of the phases"
    )
    parser.add_argument("--force", action="store_true", help="always rebuild")
    args = vars(parser.parse_args(argv))
    prefix, build_dir = args.pop("prefix"), args.pop("build_dir")
    force = args.pop("force")
    try:
        programs = build(prefix, build_dir, BuildOptions(**args), force=force)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"build_openmx_postprocess: {error}\n")
    for path in programs.values():
        print(path)


if __name__ == "__main__":
    main()

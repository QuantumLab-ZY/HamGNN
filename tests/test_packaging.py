"""What an installation contains besides the Python modules."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_installation_has_the_predictor_and_native_sources_only(tmp_path):
    subprocess.run(
        [sys.executable, "setup.py", "-q", "egg_info", "--egg-base", str(tmp_path)]
        + ["build_py", "--build-lib", str(tmp_path / "lib")],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    predictor = tmp_path / "lib/hamgnn/uni_hamgnn/Uni-HamiltonianPredictor.py"
    source = ROOT / "Uni-HamGNN/Uni-HamiltonianPredictor.py"
    assert predictor.read_bytes() == source.read_bytes()
    native = tmp_path / "lib/DFT_interfaces/openmx/openmx_postprocess"
    assert (native / "makefile").is_file() and (native / "openmx.c").is_file()
    assert not (native / "openmx_postprocess").exists()
    assert not (native / "read_openmx").exists()

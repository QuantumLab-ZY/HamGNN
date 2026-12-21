# Copyright (c) 2021-2026 HamGNN Team
# SPDX-License-Identifier: GPL-3.0-only
"""Build the optional ABACUS H0 reader in the current HamGNN environment."""

from importlib.util import find_spec
import os
from pathlib import Path

from setuptools import Extension, setup


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    # Only the header library is used. No libtorch or CUDA linkage.
    include = Path(find_spec("torch").origin).parent / "include"
    if not (include / "pybind11" / "numpy.h").is_file():
        raise RuntimeError("Expected PyTorch with bundled pybind11 headers")
    setup(
        name="hamgnn-abacus-fast-h0",
        packages=[],
        ext_modules=[
            Extension(
                "_fast_h0",
                ["fast_h0.cpp"],
                include_dirs=[str(include)],
                language="c++",
                extra_compile_args=[
                    "-std=c++17", "-O3", "-g0", "-fvisibility=hidden",
                    "-ffp-contract=off", "-fno-fast-math", "-pthread",
                ],
                extra_link_args=["-pthread"],
            )
        ],
    )

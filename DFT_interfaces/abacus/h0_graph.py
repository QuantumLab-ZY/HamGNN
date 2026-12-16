# Copyright (c) 2021-2026 HamGNN Team
# SPDX-License-Identifier: GPL-3.0-only
"""Metadata and optional direct packing for scalar H0Lite inference graphs."""

import json
from pathlib import Path
import re

import numpy as np

from build_graph_from_coordinates import (
    create_neighbor_list_and_vectors,
    get_radii_from_atomic_numbers,
)
from read_abacus import ry2ha

H0LITE_FILES = ("h0rs1_nao.csr", "s0r_nao.csr")


def h0lite_log(output_dir):
    """Locate the archived log for the H0Lite pair in this directory."""
    root = Path(output_dir)
    marker = root / "get_H0-v311-strict.json"
    if not marker.is_file():
        raise FileNotFoundError(f"No running_scf.log or completed H0Lite export in {root}")
    info = json.loads(marker.read_text(encoding="utf-8"))
    if (info.get("status") != "complete" or info.get("nspin") != 1
            or info.get("generator") != "ABACUS-3.11-H0Lite-native-fft-v4"
            or set(info.get("outputs", {})) != set(H0LITE_FILES)):
        raise ValueError(f"Expected a complete scalar H0Lite H0/S0 pair in {marker}")
    # Archived absolute paths may refer to the original build host. Select
    # the exact export within this case even after the directory is moved.
    tag = Path(info["provenance_archive"]).name
    if not tag or tag == "..":
        raise ValueError(f"Invalid H0Lite archive in {marker}")
    return root / "get_H0-v311-h0lite-provenance" / tag / "running_h0lite.log"


def inference_log(output_dir):
    """Prefer the valences from the H0/S0 export even if an old SCF log is present."""
    root = Path(output_dir)
    scf = root / "running_scf.log"
    if not scf.is_file():
        return h0lite_log(root)
    if (root / "get_H0-v311-strict.json").is_file() and all(
            (root / name).is_file() for name in H0LITE_FILES):
        archived = h0lite_log(root)
        # Older exports lack valences and need their matching SCF log.
        if archived.is_file() and "valence electrons" in archived.read_text(errors="replace"):
            return archived
    return scf


def _check_scalar_pair(matrices):
    for matrix, label in zip(matrices, ("H", "S")):
        if (matrix.format_version != "hcontainer-3.11" or matrix.label != label
                or matrix.nspin != 1 or matrix.spin_index != 1):
            raise ValueError(f"Expected a scalar ABACUS 3.11 {label} matrix: {matrix.path}")


def check_h0lite_case(h0, s0, input_file):
    """Bind the standalone log to its own H0/S0 outputs and charge input."""
    path = Path(input_file)
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Missing or empty charge input: {path}")
    matrices = (h0.csr_file, s0.csr_file)
    _check_scalar_pair(matrices)
    for matrix, name in zip(matrices, H0LITE_FILES):
        if matrix.path.name != name or matrix.path.is_symlink():
            raise ValueError(f"Expected a regular H0Lite output named {name}: {matrix.path}")


def restore_cartesian_lattice(crystal, log, input_file):
    """Recover unrounded lattice vectors for the log-to-CSR consistency check.

    ABACUS prints Cartesian coordinates in units of a_0 with many digits but
    prints the lattice vectors with six significant digits. Inverting those
    rounded vectors can fail the position check even for the same structure.
    Keep the log's scale and all positions. Only refine the vectors if the
    matching STRU reproduces every printed component at the logged precision.
    The validated CSR still supplies the graph geometry.
    """
    if "CARTESIAN COORDINATES" not in log or not re.search(r"CARTESIAN COORDINATES\s*\(\s*UNIT", log):
        return
    scale = re.search(r"lattice constant \(bohr\)\s*=\s*(\S+)", log, re.I)
    if scale is None:
        return
    unit = float(scale[1])
    input_file = Path(input_file)
    match = re.search(r"^\s*stru_file\s+(\S+)", input_file.read_text(), re.M | re.I)
    stru = input_file.parent / (match[1] if match else "STRU")
    if not stru.is_file():
        return
    with stru.open() as fp:
        lines = (line.split("#")[0].split("//")[0].strip() for line in fp)
        for line in lines:
            if line == "LATTICE_VECTORS":
                rows = (row.split()[:3] for row in lines if row)
                vectors = [next(rows) for _ in range(3)]
                rounded = [[float(format(float(x), ".6g")) for x in row] for row in vectors]
                if np.array_equal(np.asarray(rounded) * unit, crystal.cell):
                    crystal.cell = np.asarray(vectors, dtype=float) * unit
                break


def _geometry_edges(crystal, radius_scale):
    """Enumerate the same strict pair cutoffs, sorted by (i, j, Rx, Ry, Rz)."""
    cell = crystal.cell
    pos = crystal.positions
    radii = np.asarray(get_radii_from_atomic_numbers(
        crystal.atomic_numbers, radius_scale=radius_scale, radius_type="abacus"))
    inv = np.linalg.inv(cell)
    # For |v| < c, |(v @ inv)[k]| <= c * ||inv[:, k]||. The nearest
    # integer image of a pair's fractional displacement adds at most 1/2.
    limit = np.floor(2 * radii.max() * np.linalg.norm(inv, axis=0) + .5).astype(int)
    shape = 2 * limit + 1
    # Bound dense temporary storage. Retain ASE's spatial bins for large cells.
    if len(pos)**2 * int(np.prod(shape)) > 2_000_000:
        edges, shifts = create_neighbor_list_and_vectors(
            pos, max_radius=radii, cell_matrix=cell, apply_pbc=True)
        pairs = np.column_stack((edges.T, shifts))
        pairs = pairs[np.lexsort(pairs.T[::-1])]
    else:
        disp = pos[:, None, :] - pos[None, :, :]
        center = np.rint(disp @ inv).astype(np.int64)
        offsets = np.indices(shape).reshape(3, -1).T - limit
        shifts = center[:, :, None, :] + offsets
        dist = np.linalg.norm(shifts @ cell - disp[:, :, None, :], axis=-1)
        i, j, k = np.nonzero(dist < (radii[:, None] + radii[None, :])[:, :, None])
        r = shifts[i, j, k]
        pairs = np.column_stack((i, j, r))[(i != j) | np.any(r != 0, axis=1)]
    if not len(pairs):
        raise ValueError("No edges remain after eliminating self-edges.")
    return np.ascontiguousarray(pairs, dtype=np.int32)


def graph_layout(crystal, basis, nao_max, radius_scale):
    """Return AO counts, padded indices and geometric edges for either H0Lite path."""
    counts = np.repeat(crystal.num_orbitals, crystal.num_atoms_per_species).astype(np.int32)
    # The reference mask uses flatnonzero, i.e. ascending padded AO slots.
    slots = []
    for z, count in zip(crystal.atomic_numbers, counts):
        if z not in basis or len(basis[z]) != count:
            raise ValueError(f"Z={z} has {count} orbitals incompatible with --nao-max {nao_max}")
        slots.append(np.sort(basis[z]))
    slots = np.concatenate(slots).astype(np.int32)
    extra = _geometry_edges(crystal, radius_scale)
    return counts, slots, extra


def neighbor_shifts(crystal, shifts, native):
    # Match getGraph's vector product for each translation and expand_graph's
    # einsum for geometry-only additions, including in skew cells.
    nbr = np.empty(shifts.shape, dtype=float)
    if native:
        starts = np.r_[0, np.flatnonzero(np.any(np.diff(shifts[:native], axis=0), axis=1)) + 1]
        vectors = [shifts[i] @ crystal.cell for i in starts]
        nbr[:native] = np.repeat(vectors, np.diff(np.r_[starts, native]), axis=0)
    nbr[native:] = np.einsum("ni, ij -> nj", shifts[native:], crystal.cell)
    return nbr


def fast_h0_graph(crystal, h0, s0, basis, nao_max, radius_scale, threads):
    """Pack validated H0/S0 matrices into the scalar graph generator's layout."""
    try:
        from _fast_h0 import read_pair
    except ImportError as exc:
        raise ImportError(
            "Build the optional reader with 'python build_fast_h0.py build_ext "
            "--inplace' in DFT_interfaces/abacus, or omit --fast-h0."
        ) from exc

    matrices = (h0.csr_file, s0.csr_file)
    _check_scalar_pair(matrices)

    counts, slots, extra = graph_layout(crystal, basis, nao_max, radius_scale)
    if any(matrix.no_u != counts.sum() for matrix in matrices):
        raise ValueError("Matrix dimensions disagree with the number of orbitals")
    bodies = [np.memmap(m.path, mode="r", dtype=np.uint8, offset=m._data_offset) for m in matrices]
    edge_index, shifts, inverse, h, s, native = read_pair(
        *bodies, h0.ncell_shift, s0.ncell_shift, counts, slots, extra, nao_max, ry2ha, threads)

    nbr = neighbor_shifts(crystal, shifts, native)
    return edge_index, inverse, shifts, nbr, h, s

# Copyright (c) 2021-2026 HamGNN Team
# SPDX-License-Identifier: GPL-3.0-only
"""Differential tests against the Python converter; only synthetic CSR data."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_graph_from_coordinates import build_graph
from h0_graph import (
    _geometry_edges, check_h0lite_case, fast_h0_graph, h0lite_log,
    restore_cartesian_lattice,
)
from read_abacus import ABACUSHS


def crystal():
    return SimpleNamespace(
        num_orbitals=[5, 13], num_atoms_per_species=[1, 1],
        species=["H", "Si"], atomic_numbers=np.array([1, 14]), num_atoms_unit_cell=2,
        cell=np.array([[10., 0., 0.], [-2., 17., 0.], [1., 0., 21.]]),
        positions=np.array([[0., 0., 0.], [3., 0., 0.]]),
    )


def record(shift, entries):
    counts = np.zeros(18, dtype=int)
    for i, _, _ in entries:
        counts[i] += 1
    values = " \n ".join(v for _, _, v in entries)
    cols = " ".join(str(j) for _, j, _ in entries)
    rows = " ".join(map(str, np.r_[0, np.cumsum(counts)]))
    return (f"{shift} {len(entries)}\n # CSR values\n {values}\n"
            f" # CSR column indices\n {cols}\n # CSR row pointers\n {rows}\n")


def matrix(path, label, body):
    path.write_text(
        "# Ionic Step 1\n"
        f"# print {label} matrix in real space (test)\n"
        "1 # number of spin directions\n1 # spin index\n"
        "18 # number of localized basis\n"
        f"{len(body)} # number of Bravais lattice vector R\n"
        "test\n1.0\n10 0 0\n-2 17 0\n1 0 21\nH Si\n1 1\nDirect\n0 0 0\n0.3 0 0\n"
        "# CSR Format\n#---\n" + "".join(body), encoding="utf-8")
    return ABACUSHS(str(path))


class TestH0Metadata(unittest.TestCase):
    def test_cartesian_log_uses_matching_unrounded_vectors_only(self):
        log = "Lattice constant (Bohr) = 2\nCARTESIAN COORDINATES ( UNIT = 2 Bohr )"
        c = crystal()
        pos = c.positions.copy()
        vectors = np.array([[16.123456, 0., 0.], [-1.11, 17., 0.], [0., 0., 14.]])
        c.cell = 2 * np.array([[16.1235, 0., 0.], [-1.11, 17., 0.], [0., 0., 14.]])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "INPUT"
            inp.write_text("INPUT_PARAMETERS\nstru_file local.stru\n")
            (root/"local.stru").write_text(
                "LATTICE_VECTORS\n16.123456 0 0\n\n-1.11 17 0 # row\n0 0 14\n")
            restore_cartesian_lattice(c, log, inp)
            np.testing.assert_array_equal(c.cell, vectors * 2)
            np.testing.assert_array_equal(c.positions, pos)
            c.cell[1, 0] = 5.
            restore_cartesian_lattice(c, log, inp)
            self.assertEqual(c.cell[1, 0], 5.)

    def test_archived_log_needs_its_own_pair_and_charge_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "INPUT"
            h = matrix(root/"h0rs1_nao.csr", "H", [record("0 0 0", [])])
            s = matrix(root/"s0r_nao.csr", "S", [record("0 0 0", [])])
            with self.assertRaises(FileNotFoundError):
                check_h0lite_case(h, s, inp)
            inp.write_text("INPUT_PARAMETERS\nnelec 5\n")
            check_h0lite_case(h, s, inp)
            wrong = matrix(root/"data-S0R-sparse_SPIN0.csr", "S", [record("0 0 0", [])])
            with self.assertRaises(ValueError):
                check_h0lite_case(h, wrong, inp)
            h.csr_file.path.rename(root/"hrs1_nao.csr")
            h.csr_file.path.symlink_to("hrs1_nao.csr")
            with self.assertRaises(ValueError):
                check_h0lite_case(h, s, inp)

    def test_inference_only_and_automatic_worker_budget(self):
        from unittest.mock import patch
        import graph_data_gen_abacus as gen

        args = SimpleNamespace(data_dirs=["case"], fast_h0=True, skip_dft_hamiltonian=False)
        with self.assertRaisesRegex(ValueError, "--skip-dft-hamiltonian"):
            gen.build_runtime_config(args)
        with patch.object(gen, "FAST_H0", True), patch.object(gen, "WORKER_THREADS", 4), \
                patch.object(gen, "get_available_cpu_count", return_value=8):
            self.assertEqual(gen.resolve_num_processes(0, 12), 2)
            self.assertEqual(gen.resolve_num_processes(0, 1), 1)

    def test_moved_case_uses_local_log_and_rejects_failed_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "get_H0-v311-strict.json"
            data = dict(status="complete", nspin=1,
                        generator="ABACUS-3.11-H0Lite-native-fft-v4",
                        outputs={"h0rs1_nao.csr": {}, "s0r_nao.csr": {}},
                        provenance_archive="/some/old/place/unique-run")
            marker.write_text(json.dumps(data))
            self.assertEqual(h0lite_log(root),
                             root/"get_H0-v311-h0lite-provenance"/"unique-run"/"running_h0lite.log")
            marker.write_text(json.dumps(dict(data, status="failed")))
            with self.assertRaises(ValueError):
                h0lite_log(root)

    def test_geometry_matches_ase_with_periodic_images(self):
        c = crystal()
        for scale in (1., 1.5):
            for offset in ([0, 0, 0], [-1, 2, 3]):
                c.positions[1] += offset @ c.cell
                ref = build_graph(radius_type="abacus", radius_scale=scale,
                                  atomic_numbers=c.atomic_numbers, lattice=c.cell, positions=c.positions)
                pairs = np.column_stack((ref.edge_index.T, ref.cell_shift))
                np.testing.assert_array_equal(_geometry_edges(c, scale), sorted(pairs.tolist()))


@unittest.skipUnless(importlib.util.find_spec("_fast_h0"), "build the optional extension first")
class TestFastH0(unittest.TestCase):
    def setUp(self):
        import graph_data_gen_abacus as gen
        self.gen = gen
        self.addCleanup(gen.configure_basis, gen.NAO_MAX)
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        # R=0 is deliberately in the middle. Stored zeros define real edges.
        self.h = [record("1 0 0", [(0, 0, "-0.00000000e+00")]),
                  record("0 0 0", [(0, 0, "-2.35714286e+00"), (4, 17, "1.23456789123456e-6"),
                                    (17, 4, "1.23456789123456e-6")]),
                  record("-1 0 0", [(0, 0, "-0")])]
        # An S-only pair on a geometric edge, a missing onsite, and an empty block.
        self.s = [record("0 0 0", [(0, 0, "1"), (5, 5, "1.")]),
                  record("-1 0 0", [(0, 5, ".25")]),
                  record("1 0 0", [(5, 0, "0.25")]), record("0 0 2", [])]

    def inputs(self):
        return (matrix(self.root/"h", "H", self.h),
                matrix(self.root/"s", "S", self.s))

    def test_order_shifts_values_and_padding(self):
        c = crystal()
        gen = self.gen
        for pad in gen.SUPPORTED_NAO_MAX:
            gen.configure_basis(pad)
            h, s = self.inputs()
            ref = h.getGraph(c, graph={}, isH=True)
            ref = gen.generate_expanded_graph_h0(c.atomic_numbers, c.cell, c.positions, ref, radius_scale=1.)
            sg = s.getGraph(c, graph=ref, skip=True)
            _, h0, overlap = gen.generate_hamiltonian_and_overlap(
                ref, ref, sg, c.atomic_numbers, gen.BASIS_DEF, pad)
            for threads in (1, 3):
                actual = fast_h0_graph(c, h, s, gen.BASIS_DEF, pad, 1., threads)
                expected = (ref["edge_index"], ref["inv_edge_idx"], ref["cell_shift"],
                            ref["nbr_shift"], h0, overlap)
                for x, y in zip(actual, expected):
                    self.assertEqual(x.dtype, y.dtype)
                    self.assertEqual(x.shape, y.shape)
                    self.assertEqual(x.tobytes(), y.tobytes())

    def test_bad_csr_and_basis(self):
        c = crystal()
        self.gen.configure_basis(13)
        basis = self.gen.BASIS_DEF

        def check(h, s):
            with self.assertRaises(ValueError):
                fast_h0_graph(c, h, s, basis, 13, 1., 2)

        h, s = self.inputs()
        for bad in (record("0 0 0", [(0, 0, "1"), (0, 0, "2")]),
                    record("0 0 0", [(0, 18, "1")]),
                    record("0 0 0", [(0, 0, "1")]).replace("0 1 1", "0 2 1"),
                    self.h[1] + "# Ionic Step 2\n"):
            check(matrix(self.root/"malformed", "H", [bad]), s)
        check(matrix(self.root/"asymmetric", "H", self.h[:2]), s)
        check(h, matrix(self.root/"more", "S", self.s + [record("0 0 3", [(0, 0, "nan")])]))
        check(h, matrix(self.root/"duplicate", "S", self.s + [self.s[0]]))
        c.num_orbitals = [6, 12]
        check(h, s)


if __name__ == "__main__":
    unittest.main()

# Copyright (c) 2021-2026 HamGNN Team
# SPDX-License-Identifier: GPL-3.0-only
"""Protocol and input tests without model weights. Optional real-case check below."""

import json
import os
from pathlib import Path
import socket
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from h0_graph import H0LITE_FILES, inference_log, neighbor_shifts
from hamgnn_from_abacus import AbacusReader, Predictor, _GRAPH_INPUTS, _receipt
from hamgnn_memory import MemoryReader, _buffer, _receive, _resolve_case, _same_dependencies, _send
from read_abacus import STRU


class InputTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)

    def test_case_and_declared_structure(self):
        case = self.root
        (case / "INPUT").write_text("INPUT_PARAMETERS\nstru_file atoms.stru\n")
        (case / "atoms.stru").write_text("example\n")
        (case / "STRU").write_text("different\n")
        self.assertEqual(_resolve_case(case), _resolve_case(case / "atoms.stru"))
        with self.assertRaises(ValueError):
            _resolve_case(case / "STRU")
        (case / "atoms.stru").write_text("")
        with self.assertRaises(FileNotFoundError):
            _resolve_case(case)

    def test_position_labels_and_truncation(self):
        path = self.root / "STRU"
        prefix = ("ATOMIC_SPECIES\nGa 69.7 Ga.upf\nN 14 N.upf\nNUMERICAL_ORBITAL\n"
                  "Ga_2s2p.orb\nN_2s2p.orb\nLATTICE_CONSTANT\n1\nLATTICE_VECTORS\n"
                  "8 0 0\n0 8 0\n0 0 8\nATOMIC_POSITIONS\nDirect\n")
        path.write_text(prefix + "N\n0\n1\n0 0 0\nGa\n0\n1\n0.5 0.5 0.5\n")
        with self.assertRaisesRegex(ValueError, "Expected Ga"):
            STRU(str(path))
        path.write_text(prefix + "Ga\n0\n1\n0 0 0\nN\n0\n1\n")
        with self.assertRaisesRegex(ValueError, "Truncated"):
            STRU(str(path))

    def test_legacy_log_must_describe_the_requested_frame(self):
        def cell(pos):
            return SimpleNamespace(species=["Si"], num_orbitals=[13], num_atoms_per_species=[1],
                                   cell=np.eye(3) * 8, positions=np.array([pos]))
        ref = cell([1., 2., 3.])
        AbacusReader._check_legacy_structure(ref, cell([1., 2., -5.]))
        with self.assertRaisesRegex(ValueError, "positions"):
            AbacusReader._check_legacy_structure(ref, cell([1., 2., 3.1]))

    def test_prefer_paired_export_valences(self):
        root = self.root
        old = root / "running_scf.log"
        old.write_text("old SCF log\n")
        self.assertEqual(inference_log(root), old)
        for name in H0LITE_FILES:
            (root / name).touch()
        record = dict(status="complete", nspin=1, generator="ABACUS-3.11-H0Lite-native-fft-v4",
                      outputs=dict.fromkeys(H0LITE_FILES), provenance_archive="run")
        (root / "get_H0-v311-strict.json").write_text(json.dumps(record))
        log = root / "get_H0-v311-h0lite-provenance/run/running_h0lite.log"
        log.parent.mkdir(parents=True)
        log.write_text("export without valences\n")
        self.assertEqual(inference_log(root), old)
        log.write_text("valence electrons = 4\n")
        self.assertEqual(inference_log(root), log)

    def test_resume_checks_outputs_and_retargeted_basis(self):
        names = ("prediction_hamiltonian.npy", "edges.npy")
        for name in names:
            np.save(self.root / name, np.arange(3))
        identity = dict(device="cpu")
        receipt = dict(identity=identity, status="complete",
                       outputs={f: _receipt(self.root / f) for f in names})
        self.assertTrue(Predictor._matches(self.root, receipt, identity))
        self.assertFalse(Predictor._matches(self.root, receipt, dict(device="cuda")))
        (self.root / names[1]).write_bytes(b"")
        self.assertFalse(Predictor._matches(self.root, receipt, identity))
        link = self.root / "basis.orb"
        for name in ("first.orb", "second.orb"):
            (self.root / name).write_text("test\n")
        link.symlink_to("first.orb")
        ref = _receipt(link)
        dep = dict(declared_path=str(link), path=ref["path"], size=ref["bytes"], mtime_ns=ref["mtime_ns"])
        self.assertTrue(_same_dependencies([dep]))
        link.unlink()
        link.symlink_to("second.orb")
        self.assertFalse(_same_dependencies([dep]))


@unittest.skipUnless(hasattr(socket, "SCM_RIGHTS"), "Unix descriptor passing required")
class TransportTests(unittest.TestCase):
    def test_truncated_response(self):
        left, right = socket.socketpair()
        with left, right:
            _send(left, "case with spaces")
            self.assertEqual(_receive(right), "case with spaces")
            left.sendall(struct.pack("=I", 5) + b"hi")
            left.shutdown(socket.SHUT_WR)
            with self.assertRaises(EOFError):
                _receive(right)

    def test_graph_owns_memory_after_sender_closes(self):
        # Synthetic native packet with one atom and two inverse periodic edges.
        index = np.array([0, 0, 0, 0, 1, 0, 1, 0, 0, -1, 0, 0], dtype=np.int64)
        values = np.array([1., 2., 3., 4., 5., 6.], dtype=np.float32)
        blob = index.tobytes() + values.tobytes()
        left, right = socket.socketpair()
        with left, right, tempfile.TemporaryFile() as f:
            f.write(blob)
            f.flush()
            ancillary = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, struct.pack("=i", f.fileno()))]
            left.sendmsg([b"G"], ancillary)
            with self.assertRaises(ValueError):
                _buffer(right, len(blob) + 4)
            left.sendmsg([b"G"], ancillary)
            allocation = _buffer(right, len(blob))
        crystal = SimpleNamespace(atomic_numbers=[1], cell=np.eye(3) * 5., positions=np.zeros((1, 3)))
        reader = MemoryReader.__new__(MemoryReader)
        reader.pad, reader._neighbor_shifts = 1, neighbor_shifts
        info = dict(edges=2, native=2)
        graph = reader._graph(crystal, 0., info, allocation)
        del allocation
        self.assertEqual(graph.inv_edge_idx.tolist(), [1, 0])
        self.assertEqual(graph.nbr_shift[:, 0].tolist(), [5., -5.])
        self.assertEqual(graph.Hon0.item(), 1.)
        self.assertEqual(graph.Hoff0[:, 0].tolist(), [2., 3.])
        self.assertEqual(graph.Son.item(), 4.)
        self.assertEqual(graph.Soff[:, 0].tolist(), [5., 6.])
        with self.assertRaisesRegex(ValueError, "dimensions"):
            reader._graph(crystal, 0., info, blob[:-4])


@unittest.skipUnless(os.getenv("HAMGNN_H0_MEMORY") and os.getenv("HAMGNN_TEST_CASE"),
                     "Set HAMGNN_H0_MEMORY and HAMGNN_TEST_CASE for a real H0Lite case")
class H0LiteIntegration(unittest.TestCase):
    def test_worker_against_fresh_file_export(self):
        # The caller supplies both original ABACUS inputs and their completed H0Lite pair.
        case = Path(os.environ["HAMGNN_TEST_CASE"])
        options = dict(nao_max=int(os.getenv("HAMGNN_TEST_NAO_MAX", "27")),
                       radius_scale=float(os.getenv("HAMGNN_TEST_RADIUS_SCALE", "1.0")),
                       h0_operator=os.getenv("HAMGNN_TEST_H0_OPERATOR", "T+Vnl"))
        reference = AbacusReader(HERE, reader="python", **options).read(case)
        with MemoryReader(HERE, **options) as reader:
            first = reader.read(case)
            self.assertFalse(reader.last["cache_hit"])
            second = reader.read(case)
            self.assertTrue(reader.last["cache_hit"])
        for field in _GRAPH_INPUTS:
            expected = reference[field].numpy()
            for graph in (first, second):
                actual = graph[field].numpy()
                self.assertEqual(actual.shape, expected.shape, field)
                self.assertEqual(actual.dtype, expected.dtype, field)
                self.assertEqual(actual.tobytes() == expected.tobytes(), True, field)


if __name__ == "__main__":
    unittest.main()

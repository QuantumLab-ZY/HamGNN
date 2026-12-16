#!/usr/bin/env python3
# Copyright (c) 2021-2026 HamGNN Team
# SPDX-License-Identifier: GPL-3.0-only
"""Predict scalar HamGNN H(R) from an ABACUS case, without a graph dataset.

Use Predictor.from_checkpoint(...) once, then H, graph = predictor.predict(case).
The graph remains on the CPU. H is in Hartree, with onsite rows followed by
offsite rows in graph.edge_index order. No SCF target is passed to the model.
"""
from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
from importlib import import_module, util
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from time import perf_counter
import warnings


def _receipt(path):
    p = Path(path).resolve(strict=True)
    s = p.stat()
    return dict(path=str(p), bytes=s.st_size, mtime_ns=s.st_mtime_ns)


def _module_at(name, directory):
    """Import a checkout explicitly. Do not mix two versions in one process."""
    path = Path(directory).resolve(strict=True)
    if not sys.path or sys.path[0] != str(path):
        if str(path) in sys.path:
            sys.path.remove(str(path))
        sys.path.insert(0, str(path))
    module = import_module(name)
    if path not in Path(module.__file__).resolve().parents:
        raise ImportError(f"{name} came from {module.__file__}, expected {path}")
    return module


@contextmanager
def _converter_imports(root):
    # The ABACUS converter uses flat imports such as 'utils'. Preserve callers'
    # modules and keep each reader's mutable configuration separate.
    names = ("graph_data_gen_abacus", "utils", "read_abacus", "abacus_csr",
             "build_graph_from_coordinates", "h0_graph")
    previous = {key: sys.modules.pop(key, None) for key in names}
    sys.path.insert(0, str(root))
    try:
        yield
    finally:
        sys.path.pop(0)
        for name, old in previous.items():
            sys.modules.pop(name, None)
            if old is not None:
                sys.modules[name] = old


class AbacusReader:
    """One reader per sequential case stream. No temporary graph or serialization."""

    def __init__(self, interface_dir, nao_max, radius_scale=None, threads=1, reader="auto",
                 bare_charge=None, h0_operator="T+Vnl"):
        self.root = Path(interface_dir).resolve(strict=True)
        self.pad, self.threads = int(nao_max), int(threads)
        if h0_operator not in ("T+Vnl", "T+Vnl+Vl"):
            raise ValueError(f"Unknown H0 convention: {h0_operator}")
        self.h0_operator = h0_operator
        self.orbital_l = None
        if reader not in ("auto", "fast", "python"):
            raise ValueError(f"Unknown reader: {reader}")
        with _converter_imports(self.root):
            self.gen = _module_at("graph_data_gen_abacus", self.root)
            if not hasattr(self.gen, "fast_h0_graph"):
                raise ImportError("Select DFT_interfaces/abacus with H0Lite support")
            available = util.find_spec("_fast_h0") is not None
            if reader != "python" and available:
                _module_at("_fast_h0", self.root)
        if reader == "fast" and not available:
            raise ImportError(f"Build with: {sys.executable} {self.root}/build_fast_h0.py build_ext --inplace")
        self.reader = reader
        self.use_fast = reader != "python" and available
        # A model's internal neighbour scale is not its external graph recipe.
        self.scale = float(self.gen.RADIUS_SCALE_FACTOR if radius_scale is None else radius_scale)
        if not math.isfinite(self.scale) or self.scale <= 0 or self.threads < 1:
            raise ValueError("radius_scale and threads must be positive")
        self.bare_charge = bare_charge
        self.gen.configure_basis(self.pad)
        if bare_charge is not None and (not math.isfinite(bare_charge) or
                not self.gen.DOPING_CHARGE_MIN <= bare_charge <= self.gen.DOPING_CHARGE_MAX):
            raise ValueError("Charge outside the graph converter's range")

    def inputs(self, case):
        root = Path(case).resolve(strict=True)
        output = root / "OUT.ABACUS"
        matrices = self.gen.resolve_matrix_paths(str(output), require_h=False)
        h, s = matrices["h0"], matrices["s0"]
        if (h.name == "h0rs1_nao.csr") != (s.name == "s0r_nao.csr"):
            raise ValueError("Mixed 3.10 and 3.11 H0/S0 filenames")
        for p in (h, s):
            if p.is_symlink():
                raise ValueError(f"Expected genuine regular H0/S0 files: {p}")
        if h.samefile(s):
            raise ValueError("H0 and S0 must be distinct")
        ordinary = ("hrs1_nao.csr", "sr_nao.csr", "data-HR-sparse_SPIN0.csr", "data-SR-sparse_SPIN0.csr")
        for p in [*(output / f for f in ordinary), *output.glob("hrs1g*_nao.csr")]:
            if p.is_file() and (p.samefile(h) or p.samefile(s)):
                raise ValueError(f"Ordinary matrix used as H0/S0: {p}")
        files = dict(h0=h, s0=s)
        log = output / "running_scf.log"
        marker = output / "get_H0-v311-strict.json"
        if self.bare_charge is not None:
            if marker.exists() or log.exists() or (root / "INPUT").exists():
                raise ValueError("--bare-charge is only for a STRU and H0/S0 without INPUT or logs")
            files["stru"] = root / "STRU"
        else:
            inp = root / "INPUT"
            text = inp.read_text()
            if not text.strip():
                raise ValueError(f"Empty INPUT in {root}")
            if re.search(r"^\s*(?:nspin\s+[24]|(?:lspinorb|noncolin)\s+(?:1|true|\.true\.))\s*(?:$|#|//)",
                         text, re.I | re.M):
                raise ValueError(f"Expected a scalar, non-SOC INPUT in {root}")
            match = re.search(r"^\s*stru_file\s+(\S+)", text, re.I | re.M)
            files["stru"] = root / (match[1] if match else "STRU")
            files["input"] = inp
            if marker.is_file():
                info = json.loads(marker.read_text())
                run = info.get("execution", {})
                op = info.get("operator_contract", "").split(";")[0]
                if (info.get("status") != "complete" or info.get("nspin") != 1
                        or run.get("scf_iterations") != 0 or run.get("diagonalizations") != 0
                        or not {h.name, s.name}.issubset(info.get("outputs", {}))):
                    raise ValueError(f"Invalid scalar H0Lite export in {marker}")
                if op != "H0=" + self.h0_operator:
                    raise ValueError(f"Expected H0={self.h0_operator}, got {op!r} in {marker}")
                files["marker"] = marker
            files["log"] = self.gen.inference_log(output)
        for path in files.values():
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"Missing or empty input: {path}")
        return files

    def read(self, case):
        """Return a PyG Data directly. The converter's CLI and writers are never run."""
        root = Path(case).resolve(strict=True)
        return self._read(root, self.inputs(root))

    def _read(self, root, files):
        out = root / "OUT.ABACUS"
        new = files["h0"].name == "h0rs1_nao.csr" and files["s0"].name == "s0r_nao.csr"
        if self.reader == "fast" and not new:
            raise ValueError("--reader fast requires a 3.11 H0Lite pair")
        gen = self.gen
        # Compare the requested frame with the headers even if the archived
        # log and both matrices all belong to the same stale frame.
        crystal = self._structure(files)
        with closing(gen.ABACUSHS(str(files["h0"]))) as h, closing(gen.ABACUSHS(str(files["s0"]))) as s:
            if new:
                if "input" in files:
                    gen.check_h0lite_case(h, s, files["input"])
                crystal = gen.select_structure_for_matrices(crystal, h, s)
            elif any(x.csr_file.format_version != "legacy-3.10" for x in (h, s)):
                raise ValueError("Expected a legacy 3.10 H0/S0 pair")
            elif "log" in files:
                logged = gen.STRU(str(files["log"]))
                gen.restore_cartesian_lattice(logged, files["log"].read_text(), files["input"])
                self._check_legacy_structure(crystal, logged)
            if self.bare_charge is not None:
                if not self.use_fast or not new:
                    raise ValueError("Bare input requires the fast reader and a 3.11 H0Lite pair")
                return self._bare(crystal, h, s)
        # 'npz' requests a Data object from generate_graph instead of pickled
        # LMDB bytes. Only the converter's main() creates a file or directory.
        gen.configure_runtime(dict(
            data_dirs=[str(root)], scf_output_dirs=[str(out)], input_file_paths=[str(files["input"])],
            graph_data_folder=None, output_format="npz", num_processes=1, worker_threads=self.threads,
            chunksize=1, lmdb_commit_interval=1, if_hamnet=False, max_scf_iterations=200,
            nao_max=self.pad, radius_scale=self.scale, skip_dft_hamiltonian=True,
            fast_h0=self.use_fast and new))
        _, ok, graph, payload = gen.generate_graph((0, str(out)))
        if not ok or graph is None or payload is not None:
            raise ValueError(f"ABACUS graph conversion failed for {root}. See the converter diagnostic.")
        return graph

    @staticmethod
    def _check_legacy_structure(crystal, logged):
        """3.10 matrices lack a cell header. Bind the log geometry to the requested STRU."""
        import numpy as np
        if (logged.species != crystal.species or logged.num_orbitals != crystal.num_orbitals
                or logged.num_atoms_per_species != crystal.num_atoms_per_species
                or logged.positions.shape != crystal.positions.shape
                or not np.allclose(logged.cell, crystal.cell, rtol=1.1e-5, atol=1e-6)):
            raise ValueError("Inconsistent STRU and ABACUS 3.10 log")
        delta = (np.linalg.solve(crystal.cell.T, crystal.positions.T)
                 - np.linalg.solve(logged.cell.T, logged.positions.T)).T
        distances = np.linalg.norm((delta - np.rint(delta)) @ crystal.cell, axis=1)
        if not np.all(np.isfinite(distances) & (distances <= 1e-5)):
            raise ValueError("Atomic positions differ between STRU and ABACUS 3.10 log")

    def _structure(self, files):
        """Check the actual STRU and shell layout before packing atomic blocks."""
        g = self.gen
        logged = {}
        if "log" in files:
            species = None
            with files["log"].open() as log:
                for line in log:
                    if "TOTAL ATOM NUMBER" in line:
                        break
                    if "atom label" in line.lower():
                        species = line.split("=")[-1].strip()
                        logged[species] = {}
                    match = re.match(r"\s*L=(\d+),\s*number of zeta\s*=\s*(\d+)", line)
                    if match and species and int(match[2]):
                        logged[species][int(match[1])] = int(match[2])
        shells = []
        # Use the actual shell counts when an orbital filename is not descriptive.
        class CheckedSTRU(g.STRU):
            def parse_orbitals(self, suffix):
                label = self.species[len(shells)]
                values = logged.get(label, {})
                if re.fullmatch(r"\d+s(?:\d+p)?(?:\d+d)?(?:\d+f)?", suffix):
                    named = {"spdf".index(l): int(n) for n, l in re.findall(r"(\d+)([spdf])", suffix) if int(n)}
                    if values and values != named:
                        raise ValueError(f"Inconsistent orbital shells for {label} in log and STRU")
                    values = named
                if not values:
                    raise ValueError(f"Missing shell counts for {label}. Provide standard NAO names or a log.")
                shells.append(values)
                return sum((2*l+1)*n for l, n in values.items())

            def _process_atomic_positions(self, fp, line):
                if line.lower() not in ("direct", "cartesian"):
                    raise ValueError("Expected Direct or Cartesian coordinates in STRU")
                super()._process_atomic_positions(fp, line)
        crystal = CheckedSTRU(str(files["stru"]))
        if len(shells) != len(crystal.species) or len(shells) != len(crystal.num_atoms_per_species):
            raise ValueError("Inconsistent STRU species, orbitals or positions")
        if self.orbital_l is not None:
            start = 0
            for count, values in zip(crystal.num_atoms_per_species, shells):
                z = int(crystal.atomic_numbers[start])
                actual = sorted(l for l, n in values.items() for _ in range((2*l+1)*n))
                expected = sorted(self.orbital_l[i] for i in g.BASIS_DEF.get(z, ()))
                if actual != expected:
                    raise ValueError(f"Orbital shell mismatch for Z={z}, got {values}")
                start += count
        return crystal

    def _bare(self, crystal, h, s):
        """Reduced input for explicitly declared charge and standard named NAOs."""
        g = self.gen
        edges, inverse, shifts, nbr, h0, s0 = g.fast_h0_graph(
            crystal, h, s, g.BASIS_DEF, self.pad, self.scale,
            min(self.threads, g.get_available_cpu_count()))
        return self._pack(crystal, self.bare_charge, edges, inverse, shifts, nbr, h0, s0)

    @staticmethod
    def _pack(crystal, charge, edges, inverse, shifts, nbr, h0, s0):
        import numpy as np
        import torch
        from torch_geometric.data import Data
        n = len(crystal.atomic_numbers)
        return Data(z=torch.as_tensor(np.asarray(crystal.atomic_numbers), dtype=torch.long),
                    pos=torch.as_tensor(crystal.positions, dtype=torch.float32),
                    cell=torch.as_tensor(crystal.cell[None], dtype=torch.float32),
                    node_counts=torch.tensor([n]), edge_index=torch.from_numpy(edges),
                    inv_edge_idx=torch.from_numpy(inverse), cell_shift=torch.from_numpy(shifts),
                    nbr_shift=torch.as_tensor(nbr, dtype=torch.float32),
                    Hon0=torch.from_numpy(h0[:n]), Hoff0=torch.from_numpy(h0[n:]),
                    Son=torch.from_numpy(s0[:n]), Soff=torch.from_numpy(s0[n:]),
                    doping_charge=torch.tensor([charge], dtype=torch.float32))


_GRAPH_INPUTS = ("z", "pos", "cell", "edge_index", "cell_shift", "nbr_shift",
                 "inv_edge_idx", "node_counts", "Hon0", "Hoff0", "Son", "Soff",
                 "doping_charge")


def _validate_model(config):
    out = config.output_nets.HamGNN_out
    rep = config.representation_nets.HamGNN_pre
    if config.setup.property.lower() != "hamiltonian" or out.ham_type.lower() != "abacus":
        raise ValueError("Expected an ABACUS Hamiltonian configuration")
    if any(getattr(out, k, False) for k in ("soc_switch", "collinear_spin", "spin_constrained")):
        raise ValueError("This inference interface supports scalar non-SOC models")
    if getattr(rep, "build_internal_graph", False):
        raise ValueError("Use a checkpoint configured for the external ABACUS graph")
    if config.setup.precision not in (32, 64):
        raise ValueError("Expected precision 32 or 64")
    return out, rep


def _model_root(root):
    root = root or os.getenv("HAMGNN_ROOT")
    checkout = Path(__file__).resolve().parents[2]
    if root or (checkout / "hamgnn" / "__init__.py").is_file():
        return _module_at("hamgnn", root or checkout)
    return import_module("hamgnn")


class Predictor:
    """One frozen scalar HamGNN. Call sequentially and reuse across all frames."""

    def __init__(self, model, reader, device="cpu"):
        import torch
        self.device = torch.device(device)
        self.reader = reader
        self.model = model.eval().to(self.device)
        self.dtype = next(self.model.parameters()).dtype
        head = self.model.output_module
        if head.nao_max != reader.pad or head.ham_type != "abacus":
            raise ValueError("HamGNN and reader basis settings differ")
        reader.orbital_l = [ir.l for mul, ir in head.row for _ in range(mul * ir.dim)]
        if len(reader.orbital_l) != reader.pad:
            raise ValueError("HamGNN angular-momentum layout does not match nao_max")
        if any(getattr(head, flag, False) for flag in (
                "soc_switch", "spin_constrained", "collinear_spin", "zero_point_shift",
                "calculate_band_energy")):
            raise ValueError("A raw scalar Hamiltonian head without target alignment is required")
        self.settings = {}

    @classmethod
    def from_checkpoint(cls, config, checkpoint, *, hamgnn_root=None, interface_dir=None,
                        device="cpu", threads=1, radius_scale=None, reader="auto",
                        builder=None, bare_charge=None, trusted_checkpoint=False,
                        h0_operator="T+Vnl"):
        """Use the checkpoint's own model implementation and external graph recipe.

        builder is an optional trusted module:function with build_hamgnn_model's
        signature. It cannot replace a failed strict weight load.
        """
        import torch
        package = _model_root(hamgnn_root)
        from hamgnn.config.config_parsing import load_config
        from hamgnn.models.Model import Model
        cfg = load_config(str(config))
        out, rep = _validate_model(cfg)
        source = Path(package.__file__).resolve().parents[1]
        interface_dir = (interface_dir or os.getenv("HAMGNN_ABACUS_INTERFACE")
                         or Path(__file__).resolve().parent)
        if callable(reader):
            graph_reader = reader(interface_dir, out.nao_max, radius_scale, threads,
                                  h0_operator=h0_operator)
            reader = graph_reader.reader
        else:
            graph_reader = AbacusReader(interface_dir, out.nao_max, radius_scale, threads,
                                        reader, bare_charge, h0_operator)
        # Never fit the energy origin to a target or compute reference bands.
        original_shift = bool(getattr(out, "zero_point_shift", True))
        original_bands = bool(out.calculate_band_energy)
        out.zero_point_shift = out.calculate_band_energy = False
        out.get_nonzero_mask_tensor = False
        if builder:
            name, func = builder.split(":")
            build = getattr(import_module(name), func)
        else:
            from hamgnn.main import build_hamgnn_model as build
        trunk, head, post = build(cfg)
        model = Model(representation=trunk, output=head, post_processing=post,
                      losses=cfg.losses_metrics.losses, validation_metrics=cfg.losses_metrics.metrics)
        dtype = torch.float32 if cfg.setup.precision == 32 else torch.float64
        model.to(dtype=dtype)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=not trusted_checkpoint)
        state = saved.get("state_dict", saved)
        model.load_state_dict(state, strict=True)
        del state, saved
        model.requires_grad_(False)
        if hasattr(trunk, "use_gradient_checkpointing"):
            trunk.use_gradient_checkpointing = False
        if hasattr(head, "calculate_sparsity"):
            head.calculate_sparsity = False
        obj = cls(model, graph_reader, device)
        helpers = {name: _receipt(graph_reader.root / (name + ".py"))
                   for name in ("read_abacus", "utils", "build_graph_from_coordinates", "h0_graph", "abacus_csr")}
        if graph_reader.use_fast:
            helpers["_fast_h0"] = _receipt(sys.modules["_fast_h0"].__file__)
        obj.settings = dict(config=_receipt(config), checkpoint=_receipt(checkpoint),
                            source=str(source), builder=builder or "hamgnn.main:build_hamgnn_model",
                            model_builder=_receipt(sys.modules[build.__module__].__file__),
                            trunk=_receipt(sys.modules[trunk.__class__.__module__].__file__),
                            model_head=_receipt(sys.modules[head.__class__.__module__].__file__),
                            converter_helpers=helpers, h0_operator=h0_operator,
                            interface=_receipt(graph_reader.gen.__file__),
                            bridge=_receipt(__file__), precision=cfg.setup.precision,
                            add_H0=bool(head.add_H0), nao_max=graph_reader.pad,
                            reader=reader, fast_available=graph_reader.use_fast,
                            radius_scale=graph_reader.scale, bare_charge=bare_charge,
                            source_zero_point_shift=original_shift, source_calculate_bands=original_bands,
                            zero_point_shift=False, calculate_band_energy=False,
                            charge_input=bool(getattr(rep, "apply_charge_doping", False)))
        return obj

    def forward(self, graph):
        """Run the real model on input fields only, leaving the caller's Data intact."""
        import torch
        from torch_geometric.data import Batch, Data
        head = self.model.output_module
        for z in set(graph.z.tolist()):
            if z not in head.basis_def or z not in self.reader.gen.BASIS_DEF or (
                    sorted(head.basis_def[z]) != sorted(self.reader.gen.BASIS_DEF[z])):
                raise ValueError(f"Orbital layout mismatch for atomic number {z}")
        n, e = graph.z.numel(), graph.edge_index.shape[1]
        width = self.reader.pad ** 2
        if graph.Hon0.shape != (n, width) or graph.Hoff0.shape != (e, width):
            raise ValueError("Unexpected H0 dimensions")
        if graph.Son.shape != graph.Hon0.shape or graph.Soff.shape != graph.Hoff0.shape:
            raise ValueError("Unexpected S0 dimensions")
        if graph.doping_charge.item() and self.settings.get("charge_input") is False:
            warnings.warn("The model has no charge feature. Changing net charge alone cannot adapt its prediction.")
        # Single-case batching isolates in-place feature updates in the GNN.
        inputs = Data(**{k: graph[k] for k in _GRAPH_INPUTS})
        batch = Batch.from_data_list([inputs]).to(self.device)
        if self.dtype == torch.float64:
            batch.apply(lambda t: t.double() if torch.is_tensor(t) and t.is_floating_point() else t)
        # The scalar head insists on a 'hamiltonian' key before checking its
        # disabled alignment flag. An empty tensor provides no target values.
        batch.hamiltonian = batch.Hon0.new_empty(0)
        old = torch.get_default_dtype()
        try:
            torch.set_default_dtype(self.dtype)
            with torch.no_grad():
                predicted = self.model(batch)["hamiltonian"].detach().cpu()
        finally:
            torch.set_default_dtype(old)
        if predicted.shape != (n + e, width) or not torch.isfinite(predicted).all():
            raise ValueError(f"Invalid predicted Hamiltonian: {tuple(predicted.shape)}")
        return predicted

    def predict(self, case):
        """Return CPU tensor H [atoms+edges, nao_max²] and the in-memory input graph."""
        graph = self.reader.read(case)
        return self.forward(graph), graph

    def save(self, case, output_dir, *, resume=False):
        """Publish the final H and its row index atomically, never a PyG graph."""
        case = Path(case).absolute()
        target = Path(output_dir) / case.name
        if not case.name:
            raise ValueError("Expected a named case directory")
        if resume and not self.settings:
            raise ValueError("Resume requires model identity. Use Predictor.from_checkpoint().")
        files = self.reader.inputs(case)
        marker = json.loads(files["marker"].read_text()) if "marker" in files else {}
        generation = {key: marker.get(key) for key in ("generator", "operator_contract", "numerical_backend")}
        identity = dict(inputs={k: _receipt(p) for k, p in files.items()},
                        model=self.settings, device=str(self.device), generation=generation)
        if target.exists():
            done = target / "complete.json"
            if resume and done.is_file():
                record = json.loads(done.read_text())
                if self._matches(target, record, identity):
                    return target, True
            raise FileExistsError(f"Existing prediction or incompatible resume: {target}")
        start = perf_counter()
        graph = self.reader._read(case.resolve(), files)
        h = self.forward(graph)
        elapsed = perf_counter() - start
        self._publish(target, identity, graph, h, graph_and_forward_s=elapsed)
        return target, False

    @staticmethod
    def _matches(target, record, identity):
        """Check completion, sources and both output files before skipping a case."""
        return (record.get("status") == "complete" and record.get("identity") == identity
                and all((target / name).is_file() and _receipt(target / name) == record.get("outputs", {}).get(name)
                        for name in ("prediction_hamiltonian.npy", "edges.npy")))

    def _publish(self, target, identity, graph, h, **metadata):
        import numpy as np
        edges = np.column_stack((graph.edge_index.numpy().T, graph.cell_shift.numpy()))
        z = graph.z.tolist()
        record = dict(status="complete", identity=identity, shape=list(h.shape),
                      units="Hartree", ordering="onsite, then edges[i,j,Rx,Ry,Rz] (zero based)",
                      z=z, basis={str(i): sorted(map(int, self.reader.gen.BASIS_DEF[i])) for i in set(z)},
                      charge=float(graph.doping_charge.item()), graph_dataset_written=False,
                      dtype=str(h.dtype), outputs={}, **metadata)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".inference-", dir=target.parent) as tmp:
            stage = Path(tmp)
            for name, array in (("prediction_hamiltonian.npy", h.numpy()), ("edges.npy", edges)):
                np.save(stage / name, array, allow_pickle=False)
                record["outputs"][name] = dict(_receipt(stage / name), path=str(target.resolve() / name))
            (stage / "complete.json").write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
            stage.rename(target)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path, help="Training-compatible YAML configuration")
    p.add_argument("--checkpoint", required=True, type=Path, help="Lightning checkpoint or strict state_dict")
    p.add_argument("--trusted-checkpoint", action="store_true",
                   help="Allow full torch deserialization for a trusted local training checkpoint")
    p.add_argument("--hamgnn-root", type=Path, help="HamGNN model checkout (default HAMGNN_ROOT or installed)")
    p.add_argument("--interface-dir", type=Path,
                   help="Directory containing the H0Lite ABACUS converter (default HAMGNN_ABACUS_INTERFACE)")
    p.add_argument("--builder", help="Optional trusted training builder as module:function")
    p.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N")
    p.add_argument("--threads", type=int, default=1, help="Maximum CPU threads per step")
    p.add_argument("--reader", choices=("auto", "fast", "python"), default="auto")
    p.add_argument("--radius-scale", type=float, help="External graph scale used in training (converter default 1.0)")
    p.add_argument("--h0-operator", choices=("T+Vnl", "T+Vnl+Vl"), default="T+Vnl",
                   help="Training H0 convention, checked against the H0Lite marker when present")
    p.add_argument("--bare-charge", type=float,
                   help="Explicit net charge for bare STRU and original 3.11 H0/S0 (no logs or INPUT)")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--data-dirs", nargs="+", type=Path, help="One or more ABACUS case roots")
    group.add_argument("--case-list", type=Path, help="One directory per line, relative to the list file")
    p.add_argument("--output-dir", required=True, type=Path, help="One subdirectory per case basename")
    p.add_argument("--resume", action="store_true", help="Skip completed matching predictions only")
    args = p.parse_args(argv)
    cases = args.data_dirs
    if args.case_list:
        cases = [args.case_list.parent / s.strip() for s in args.case_list.read_text().splitlines()
                 if s.strip() and not s.lstrip().startswith("#")]
    if not cases or len({c.name for c in cases}) != len(cases):
        p.error("Provide at least one case with a unique basename for each output")
    if args.threads < 1:
        p.error("--threads must be positive")
    import torch
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    torch.set_num_threads(min(args.threads, cpus))
    torch.set_num_interop_threads(1)
    predictor = Predictor.from_checkpoint(
        args.config, args.checkpoint, hamgnn_root=args.hamgnn_root, interface_dir=args.interface_dir,
        builder=args.builder, trusted_checkpoint=args.trusted_checkpoint, device=args.device,
        radius_scale=args.radius_scale, reader=args.reader, threads=args.threads, bare_charge=args.bare_charge,
        h0_operator=args.h0_operator)
    for case in cases:
        output, skipped = predictor.save(case, args.output_dir, resume=args.resume)
        print("REUSED" if skipped else "SAVED", output, flush=True)


if __name__ == "__main__":
    main()

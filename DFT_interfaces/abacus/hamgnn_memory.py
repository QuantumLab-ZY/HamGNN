#!/usr/bin/env python3
# Copyright (c) 2021-2026 HamGNN Team
# SPDX-License-Identifier: GPL-3.0-only
"""ABACUS H0Lite -> scalar HamGNN, without CSR or graph files.

One Linux worker per sequential stream. Keep the reader or predictor in a
'with' block. Each returned graph owns its storage, including after close().
See hamgnn_from_abacus.py for the checkpoint loader and external graph contract.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import mmap
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import tempfile
from time import perf_counter
from types import SimpleNamespace
from functools import partial

if __package__:
    from .hamgnn_from_abacus import AbacusReader, Predictor, _converter_imports, _receipt
else:
    from hamgnn_from_abacus import AbacusReader, Predictor, _converter_imports, _receipt

_PROTOCOL = "H0MEM1 h0lite-v311-memory-20261216-r3"


def _resolve_case(case):
    path = Path(case).absolute()
    root = (path if path.is_dir() else path.parent).resolve(strict=True)
    inp = root / "INPUT"
    match = re.search(r"^\s*stru_file\s+(\S+)", inp.read_text(), re.I | re.M)
    stru = root / (match[1] if match else "STRU")
    if not stru.is_file() or not stru.stat().st_size:
        raise FileNotFoundError(f"Expected a nonempty ABACUS structure at {stru}")
    if not path.is_dir() and not path.samefile(stru):
        raise ValueError(f"{path} is not the structure declared in {inp}")
    return root, {"stru": stru, "input": inp}


def _read_bytes(channel, size):
    parts = []
    while size:
        chunk = channel.recv(size)
        if not chunk:
            raise EOFError("H0Lite stopped before returning a complete frame")
        parts.append(chunk)
        size -= len(chunk)
    return b"".join(parts)


def _receive(channel):
    size, = struct.unpack("=I", _read_bytes(channel, 4))
    return _read_bytes(channel, size).decode()


def _send(channel, path):
    data = os.fsencode(path)
    channel.sendall(struct.pack("=I", len(data)) + data)


def _buffer(channel, size):
    msg, ancillary, flags, _ = channel.recvmsg(1, socket.CMSG_SPACE(4))
    if len(ancillary) != 1 or ancillary[0][:2] != (socket.SOL_SOCKET, socket.SCM_RIGHTS):
        raise RuntimeError("H0Lite did not return the graph allocation")
    fd, = struct.unpack("=i", ancillary[0][2])
    try:
        if msg != b"G" or flags & socket.MSG_CTRUNC or os.fstat(fd).st_size != size:
            raise ValueError("Incomplete H0Lite allocation")
        return mmap.mmap(fd, size, access=mmap.ACCESS_WRITE)
    finally:
        os.close(fd)


class MemoryReader(AbacusReader):
    """Read original INPUT, STRU, PP and NAO files. No precomputed matrices."""

    def __init__(self, interface_dir, nao_max, radius_scale=None, threads=1, *,
                 executable=None, persistent=True, h0_operator="T+Vnl"):
        super().__init__(interface_dir, nao_max, radius_scale, threads,
                         reader="python", h0_operator=h0_operator)
        self.reader = "memory"
        binary = executable or os.environ.get("HAMGNN_H0_MEMORY")
        if not binary:
            raise ValueError("Set HAMGNN_H0_MEMORY or supply the memory-enabled H0Lite executable")
        self.executable = Path(binary).resolve(strict=True)
        self.persistent = bool(persistent)
        self.last = None
        self._proc = self._channel = self._log = None
        with _converter_imports(self.root):
            from abacus_csr import ABACUSCSRFile
            from h0_graph import graph_layout, neighbor_shifts
            from read_abacus import ry2ha
        self._parse_cell = ABACUSCSRFile.parse_hcontainer_structure
        self._graph_layout = graph_layout
        self._neighbor_shifts = neighbor_shifts
        self._ry2ha = ry2ha

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _start(self):
        env = dict(os.environ, OMP_NUM_THREADS=str(self.threads), OMP_PROC_BIND="FALSE",
                   OMP_DYNAMIC="FALSE", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        for name in ("GOMP_CPU_AFFINITY", "KMP_AFFINITY", "OMP_PLACES"):
            env.pop(name, None)
        self._channel, worker = socket.socketpair()
        with worker:
            self._log = tempfile.TemporaryFile(dir="/tmp")
            self._proc = subprocess.Popen(
                [str(self.executable), "--memory-worker", str(worker.fileno()),
                 str(self.threads), str(int(self.h0_operator == "T+Vnl+Vl"))],
                pass_fds=(worker.fileno(),), stdout=self._log, stderr=subprocess.STDOUT, env=env)
        hello = _receive(self._channel)
        if hello != _PROTOCOL:
            raise RuntimeError(f"Unsupported H0Lite worker {hello!r}, expected {_PROTOCOL!r}")

    def _stop(self, abort=False):
        channel, proc, log = self._channel, self._proc, self._log
        self._proc = self._channel = self._log = None
        if channel is not None:
            with channel:
                if proc is not None and not abort:
                    try:
                        _send(channel, "")
                    except OSError:
                        abort = True
        code, diag = None, ""
        if proc is not None:
            try:
                code = proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                code = proc.wait()
        if log is not None:
            with log:
                if abort or code:
                    log.seek(max(0, log.seek(0, 2) - 2500))
                    diag = log.read().decode(errors="replace").strip()
        return code, diag

    def close(self):
        code, diag = self._stop()
        if code:
            raise RuntimeError(f"H0Lite exit {code}: {diag}")

    def inputs(self, case):
        return _resolve_case(case)[1]

    def read(self, case):
        self.last = None
        root, files = _resolve_case(case)
        start = perf_counter()
        with tempfile.TemporaryDirectory(prefix="h0lite-", dir="/tmp") as tmp:
            stage = Path(tmp)
            files["log"] = stage / "running_h0lite.log"
            try:
                if self._proc is None:
                    self._start()
                else:
                    self._log.seek(0)
                    self._log.truncate()
                _send(self._channel, root)
                _send(self._channel, stage)
                geometry = _receive(self._channel)
                crystal, charge, count = self._layout(files, geometry)
                info = json.loads(_receive(self._channel))
                buffer = _buffer(self._channel, info["bytes"])
                self._evidence(stage, files["log"], info, count)
                info.update(case=str(root), worker_pid=self._proc.pid,
                            revision=_PROTOCOL.split()[1], persistent=self.persistent,
                            nao_max=self.pad, radius_scale=self.scale)
                if not self.persistent:
                    self.close()
                graph = self._graph(crystal, charge, info, buffer)
            except BaseException as exc:
                code, diag = self._stop(abort=True)
                if not isinstance(exc, Exception):
                    raise
                if isinstance(exc, (EOFError, OSError)):
                    for path in (stage / "warning_h0lite.log", files["log"]):
                        if path.is_file():
                            diag += "\n" + path.read_text(errors="replace")[-850:]
                raise RuntimeError(f"{root}: {exc} (H0Lite exit {code})\n{diag}") from exc
        info["read_s"] = perf_counter() - start
        self.last = info
        return graph

    def _layout(self, files, geometry):
        gen = self.gen
        crystal = self._structure(files)
        # The native worker sends only the UcellIO text block from this frame.
        header = SimpleNamespace(path=files["stru"], format_version="hcontainer-3.11")
        lines = [s.strip() for s in geometry.splitlines() if s.strip()]
        header.structure = self._parse_cell(lines, header.path)
        crystal.use_csr_geometry(header)
        logged = gen.STRU(str(files["log"]))
        if (logged.species != crystal.species or logged.num_orbitals != crystal.num_orbitals
                or logged.num_atoms_per_species != crystal.num_atoms_per_species):
            raise ValueError("Inconsistent species, basis or atom counts in STRU and H0Lite log")
        params = gen.read_abacus_input(str(files["input"]))
        charge = gen.calculate_doping_charge(params, gen.get_neutral_electrons(logged))
        if not gen.DOPING_CHARGE_MIN <= charge <= gen.DOPING_CHARGE_MAX:
            raise ValueError(f"Charge {charge} outside the graph converter's range")
        counts, slots, extra = self._graph_layout(crystal, gen.BASIS_DEF, self.pad, self.scale)
        self._channel.sendall(struct.pack("=iiiif", self.pad, len(counts), len(slots),
                                          len(extra), self._ry2ha))
        for data in (counts, slots, extra):
            self._channel.sendall(memoryview(data).cast("B"))
        return crystal, charge, len(slots)

    def _evidence(self, stage, log, info, count):
        text = log.read_text(errors="replace")
        contract = info["operator_contract"]
        expected = "H0=" + self.h0_operator + ";"
        if (not contract.startswith(expected) or expected not in text
                or "SCF iterations=0; diagonalizations=0" not in text
                or "Finish Time" not in text or info["threads"] != self.threads):
            raise ValueError(f"Invalid H0Lite contract: {contract}")
        for key in ("basis_dimension", "csr_precision_from_input", "setup_ms", "matrix_ms",
                    "vl_ms", "pack_us", "total_ms"):
            info[key] = int(re.search(r"^" + key + r":\s*(\d+)", text, re.M)[1])
        if info["basis_dimension"] != count or list(stage.glob("*.csr")):
            raise ValueError("H0Lite violated the in-memory graph contract")
        info.update(scf_iterations=0, diagonalizations=0)

    def _graph(self, crystal, charge, info, buffer):
        import numpy as np
        n, e, native = len(crystal.atomic_numbers), info["edges"], info["native"]
        width = self.pad ** 2
        if not 0 <= native <= e or len(buffer) != 48*e + 8*(n+e)*width:
            raise ValueError("Inconsistent H0Lite graph dimensions")
        index = np.frombuffer(buffer, np.int64, count=6*e)
        edges, inverse = index[:2*e].reshape(2, e), index[2*e:3*e]
        shifts = index[3*e:].reshape(e, 3)
        h0, s0 = np.frombuffer(buffer, np.float32, offset=48*e).reshape(2, n+e, width)
        nbr = self._neighbor_shifts(crystal, shifts, native)
        return self._pack(crystal, charge, edges, inverse, shifts, nbr, h0, s0)


def _same_dependencies(dependencies):
    for old in dependencies:
        now = _receipt(old["declared_path"])
        if (now["path"], now["bytes"], now["mtime_ns"]) != (old["path"], old["size"], old["mtime_ns"]):
            return False
    return bool(dependencies)


class HamGNNPredictor:
    """Frozen HamGNN with a sequential raw-ABACUS reader, usable in a with block."""

    def __init__(self, config, checkpoint, *, hamgnn_root=None, interface_dir=None,
                 executable=None, device="cpu", threads=1, radius_scale=None, builder=None,
                 trusted_checkpoint=False, h0_operator="T+Vnl", persistent=True):
        self.engine = Predictor.from_checkpoint(
            config, checkpoint, hamgnn_root=hamgnn_root, interface_dir=interface_dir,
            device=device, threads=threads, radius_scale=radius_scale,
            reader=partial(MemoryReader, executable=executable, persistent=persistent),
            builder=builder, trusted_checkpoint=trusted_checkpoint, h0_operator=h0_operator)
        self.reader = self.engine.reader
        self.settings = dict(self.engine.settings, reader="memory", threads=self.reader.threads,
                             memory_bridge=_receipt(__file__), executable=_receipt(self.reader.executable),
                             protocol=_PROTOCOL, persistent=self.reader.persistent)
        self.settings.pop("fast_available", None)
        self.settings.pop("bare_charge", None)
        self.last = self._ahead = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self):
        try:
            self.reader.close()
        finally:
            if self._ahead is not None:
                self._ahead.close()

    def predict_graph(self, case):
        """Return H (Hartree) and the CPU graph, including separate Son and Soff views."""
        self.last = None
        result = self.engine.predict(case)
        self.last = self.reader.last
        return result

    def predict(self, case):
        """Return H and S in matching onsite-first, then edge order, on the CPU."""
        import torch
        h, graph = self.predict_graph(case)
        return h, torch.cat((graph.Son, graph.Soff))

    def _prepared(self, cases, prefetch, output_dir=None, resume=False):
        """One producer and at most one future frame, consumed in input order."""
        def prepare(reader, case):
            plan = None if output_dir is None else self._plan(case, output_dir, resume)
            if plan is not None and plan[2]:
                return case, plan, None, None
            graph = reader.read(case)
            return case, plan, graph, reader.last

        if not prefetch:
            for case in cases:
                yield prepare(self.reader, case)
            return
        import torch
        r = self.reader
        if self.engine.device.type != "cuda" or not r.persistent or r.threads < 2:
            raise ValueError("Prefetch requires a persistent CUDA predictor and at least two CPUs")
        if torch.get_num_threads() != 1:
            raise ValueError("Use torch.set_num_threads(1) for the foreground CUDA process")
        if self._ahead is None:
            self._ahead = MemoryReader(r.root, r.pad, r.scale, r.threads - 1,
                                       executable=r.executable, h0_operator=r.h0_operator)
            self._ahead.orbital_l = r.orbital_l
        it = iter(cases)
        case = next(it, None)
        if case is None:
            return
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="h0lite") as pool:
            pending = pool.submit(prepare, self._ahead, case)
            while pending is not None:
                current = pending.result()
                case = next(it, None)
                pending = None if case is None else pool.submit(prepare, self._ahead, case)
                yield current

    def predict_many(self, cases, *, prefetch=False):
        """Yield (case, H, graph). Prefetch only for an already available trajectory."""
        for case, _, graph, info in self._prepared(cases, prefetch):
            h = self.engine.forward(graph)
            self.last = info
            yield case, h, graph

    def _plan(self, case, output_dir, resume):
        root, files = _resolve_case(case)
        if not root.name:
            raise ValueError("Expected a named ABACUS case")
        target = Path(output_dir) / root.name
        identity = dict(inputs={k: _receipt(v) for k, v in files.items()}, model=self.settings,
                        device=str(self.engine.device))
        if target.exists():
            done = target / "complete.json"
            if resume and done.is_file():
                record = json.loads(done.read_text())
                if (self.engine._matches(target, record, identity)
                        and _same_dependencies(record["generation"]["dependencies"])):
                    return target, identity, True
            raise FileExistsError(f"Existing prediction or incompatible resume: {target}")
        return target, identity, False

    def save(self, case, output_dir, *, resume=False):
        """Persist only the final prediction, its row index and the calculation receipt."""
        return next(self.save_many([case], output_dir, resume=resume))

    def save_many(self, cases, output_dir, *, resume=False, prefetch=False):
        """Yield (output directory, reused) after each successful save or verified skip."""
        for _, (target, identity, reused), graph, info in self._prepared(
                cases, prefetch, output_dir, resume):
            if not reused:
                self.last = info
                start = perf_counter()
                h = self.engine.forward(graph)
                self.engine._publish(target, identity, graph, h, generation=info, csr_written=False,
                                     forward_s=perf_counter() - start, prefetch=prefetch)
            yield target, reused


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--trusted-checkpoint", action="store_true",
                   help="Enable full torch deserialization for a trusted local training checkpoint")
    p.add_argument("--hamgnn-root", type=Path, help="Model source directory or HAMGNN_ROOT")
    p.add_argument("--interface-dir", type=Path, help="ABACUS converter or HAMGNN_ABACUS_INTERFACE")
    p.add_argument("--executable", type=Path, help="Memory-enabled H0Lite binary or HAMGNN_H0_MEMORY")
    p.add_argument("--builder", help="Optional trusted training builder as module:function")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--oneshot", action="store_true", help="Launch a new H0Lite worker per frame")
    mode.add_argument("--prefetch", action="store_true", help="CUDA trajectory, prepare one frame ahead")
    p.add_argument("--radius-scale", type=float, help="External graph recipe used in training")
    p.add_argument("--h0-operator", choices=("T+Vnl", "T+Vnl+Vl"), default="T+Vnl")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--data-dirs", nargs="+", type=Path, help="ABACUS directories or their STRU files")
    group.add_argument("--case-list", type=Path, help="One case per line, relative to the list file")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    cases = args.data_dirs
    if args.case_list:
        cases = [args.case_list.parent / line.strip() for line in args.case_list.read_text().splitlines()
                 if line.strip() and not line.lstrip().startswith("#")]
    if not cases or len({_resolve_case(case)[0].name for case in cases}) != len(cases):
        p.error("Each case directory must have a unique basename")
    if args.threads < 1 or args.threads > len(os.sched_getaffinity(0)):
        p.error("--threads must be positive and within the allocated CPUs")
    import torch
    torch.set_num_threads(args.threads if args.device == "cpu" else 1)
    torch.set_num_interop_threads(1)
    with HamGNNPredictor(
            args.config, args.checkpoint, hamgnn_root=args.hamgnn_root, interface_dir=args.interface_dir,
            executable=args.executable, builder=args.builder, trusted_checkpoint=args.trusted_checkpoint,
            device=args.device, threads=args.threads, radius_scale=args.radius_scale,
            h0_operator=args.h0_operator, persistent=not args.oneshot) as predictor:
        for output, skipped in predictor.save_many(cases, args.output_dir, resume=args.resume,
                                                   prefetch=args.prefetch):
            print("REUSED" if skipped else "SAVED", output, flush=True)


if __name__ == "__main__":
    main()

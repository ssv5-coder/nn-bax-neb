"""Shared-geometry force audit and seven-moving-image CI-NEB for Zn + H2O."""
import argparse
import csv
import importlib
import json
import os
from pathlib import Path
import time

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.mep import NEB
from ase.optimize import FIRE


class ImageCalculator(Calculator):
    """Cache one image locally while sharing one GPU model across the band."""
    implemented_properties = ["energy", "forces"]

    def __init__(self, shared):
        super().__init__()
        self.shared = shared

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        energy = self.shared.get_potential_energy(atoms)
        forces = self.shared.get_forces(atoms)
        self.results = {"energy": energy, "forces": forces.copy()}


def frozen_indices(atoms):
    if not atoms.constraints or not all(isinstance(c, FixAtoms) for c in atoms.constraints):
        raise ValueError("Expected the archived fixed bottom Zn layers")
    indices = np.unique(np.concatenate([c.get_indices() for c in atoms.constraints]))
    if set(atoms.symbols[indices]) != {"Zn"}:
        raise ValueError("Unexpected frozen species")
    return indices


def check_band(images):
    assert len(images) == 9 and images[0].get_chemical_formula() == "H2OZn84"
    for atoms in images:
        assert np.array_equal(atoms.numbers, images[0].numbers)
        assert np.allclose(atoms.cell, images[0].cell)
        assert np.array_equal(frozen_indices(atoms), frozen_indices(images[0]))
        assert np.array_equal(atoms.pbc, images[0].pbc)


def save_band(path, images):
    tmp = path.with_suffix(".tmp.traj")
    write(tmp, images)
    os.replace(tmp, path)


def commit_json(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    os.replace(tmp, path)


def optimize(args, calculator):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    ends = read(args.path, ":")
    assert len(ends) == 2
    images = [ends[0].copy() for _ in range(8)] + [ends[1].copy()]
    check_band(images)
    if (out / "result.json").exists():
        return
    restart = out / "restart.traj"
    status = out / "restart.json"
    state = {"phase": "ordinary", "step": 0, "best": None}
    if status.exists():
        state = json.loads(status.read_text())
        images = read(out / state["file"], ":")
        check_band(images)
    else:
        NEB(images, k=0.5, method="aseneb").interpolate(method="idpp", apply_constraint=True)
    for im in images:
        im.calc = ImageCalculator(calculator)
    start = time.monotonic()
    log = out / "force_history.csv"
    with log.open("a", buffering=1) as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(["slurm_job", "phase", "phase_step", "fmax_eV_A", "barrier_eV", "elapsed_s"])
        for phase, target, limit in [("ordinary", 0.2, 1000), ("climbing", 0.02, 1000)]:
            if phase == "ordinary" and state["phase"] == "climbing":
                continue
            band = NEB(images, k=0.5, method="aseneb", climb=phase == "climbing")
            opt = FIRE(band, maxstep=0.03, logfile=None)
            initial = state["step"] if state["phase"] == phase else 0
            best = state["best"] if phase == "climbing" and state["phase"] == phase else None
            for step in range(initial, limit + 1):
                forces = band.get_forces()
                fm = float(np.linalg.norm(forces, axis=1).max())
                en = np.array([im.get_potential_energy() for im in images])
                barrier = float(en[1:-1].max() - en[0])
                if not np.isfinite(np.r_[fm, en]).all():
                    raise ValueError("Nonfinite path")
                writer.writerow([os.getenv("SLURM_JOB_ID"), phase, step, fm, barrier, time.monotonic()-start])
                if phase == "climbing" and (best is None or fm < best):
                    best = fm
                    save_band(out / "best.traj", images)
                if step % 10 == 0 or fm < target or step == limit:
                    # Rotate slots so the atomic metadata always names a complete band.
                    slot = out / ("restart-%s-%s.traj" % (phase, (step // 10) % 2))
                    save_band(slot, images)
                    commit_json(status, {"phase": phase, "step": step, "best": best, "file": slot.name})
                if fm < target or step == limit:
                    if phase == "ordinary" and fm >= target:
                        raise RuntimeError("Ordinary NEB reached cap before climbing gate")
                    break
                opt.step()
        winners = read(out / "best.traj", ":")
        energies = [im.get_potential_energy() for im in winners]
        commit_json(out / "result.json", {"fmax_eV_A": best, "barrier_eV": max(energies[1:-1])-energies[0],
                    "converged": best < 0.02, "moving_images": 7, "cell_atoms": len(winners[0])})


def audit(args, calculator):
    rows = []
    frames = read(args.path, ":")
    for i, frame in enumerate(frames):
        mobile = np.ones(len(frame), dtype=bool)
        mobile[frozen_indices(frame)] = False
        ref_e = frame.get_potential_energy()
        ref_f = frame.get_forces(apply_constraint=False)[mobile]
        geom = frame.copy()
        geom.calc = calculator
        diff = geom.get_forces(apply_constraint=False)[mobile] - ref_f
        rows.append(dict(image=i, dft_eV=ref_e, model_eV=geom.get_potential_energy(),
                         force_mae_eV_A=float(np.abs(diff).mean()), force_rmse_eV_A=float(np.sqrt(np.mean(diff**2))),
                         mobile_atoms=int(mobile.sum())))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".partial")
    with tmp.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    os.replace(tmp, args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["band", "audit"])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--factory", default="uma_calculator_factory:make_uma_oc25_calculator")
    a = p.parse_args()
    module, name = a.factory.split(":")
    calc = getattr(importlib.import_module(module), name)(str(a.checkpoint), "cuda", 241)
    (optimize if a.action == "band" else audit)(a, calc)

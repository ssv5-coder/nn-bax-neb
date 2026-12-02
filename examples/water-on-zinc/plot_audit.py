"""Plot two models on exactly the same DFT geometries and record interior errors."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def compare(first, second, output):
    tables = [list(csv.DictReader(Path(p).open())) for p in (first, second)]
    arrays = []
    for rows in tables:
        if [int(x["image"]) for x in rows] != list(range(len(rows))) or len(rows) < 3:
            raise ValueError("Expected an ordered path including both endpoints")
        arrays.append({key: np.array([float(x[key]) for x in rows]) for key in rows[0]})
    a, b = arrays
    if not np.array_equal(a["dft_eV"], b["dft_eV"]) or not np.array_equal(a["mobile_atoms"], b["mobile_atoms"]):
        raise ValueError("The paired DFT references must agree")
    interior = slice(1, -1)
    fig, (ax, force) = plt.subplots(1, 2, figsize=(9.2, 3.9), layout="constrained")
    ref = a["dft_eV"] - a["dft_eV"][0]
    ax.plot(a["image"], ref, "o-", color="#252f35", label="DFT", ms=4)
    metrics = []
    for x, name, color in [(a, "Original UMA", "#a65224"), (b, "Fine-tuned UMA", "#096a83")]:
        energy = x["model_eV"] - x["model_eV"][0]
        ax.plot(x["image"], energy, "o-", color=color, label=name, ms=4)
        force.plot(x["image"][interior], x["force_mae_eV_A"][interior], "o-", color=color, ms=4)
        w = x["mobile_atoms"][interior]
        metrics.append(dict(model=name, interiors=len(w), dft_barrier_eV=max(ref),
                            model_barrier_eV=max(energy), barrier_error_eV=max(energy)-max(ref),
                            relative_energy_mae_eV=float(np.mean(np.abs((energy-ref)[interior]))),
                            mobile_force_component_mae_eV_A=np.average(x["force_mae_eV_A"][interior], weights=w),
                            mobile_force_component_rmse_eV_A=np.sqrt(np.average(x["force_rmse_eV_A"][interior]**2, weights=w))))
    ax.set(title="Energy profile", ylabel="Energy from reactant (eV)")
    force.set(title="Mobile-atom forces on interior images", ylabel="Force-component MAE (eV/Å)", ylim=(0, None))
    ax.legend(frameon=False, fontsize=8)
    for panel in (ax, force):
        panel.set_xlabel("Image index")
        panel.spines[["right","top"]].set_visible(False)
        panel.grid(axis="y", alpha=.18)
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=200)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)
    with output.with_suffix(".csv").open("w") as f:
        w=csv.DictWriter(f, fieldnames=metrics[0]);w.writeheader();w.writerows(metrics)
    return metrics


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("original");p.add_argument("fine_tuned");p.add_argument("output")
    args=p.parse_args()
    compare(args.original,args.fine_tuned,args.output)

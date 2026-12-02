"""Plot each independent BAX round once and attribute forward errors to the correct model."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


def records(source):
    data = {}
    for row in csv.DictReader(source.open()):
        i = int(row["iteration"])
        values = (float(row["surrogate_neb_fmax_eV_per_A"]),
                  float(row["force_mae_eV_per_A"]) if row["force_mae_eV_per_A"] else np.nan,
                  float(row["surrogate_neb_barrier_eV"]))
        if i in data and not np.allclose(data[i], values, rtol=1e-5, atol=1e-8, equal_nan=True):
            raise ValueError(f"Inconsistent repeats for round {i}")
        data[i] = values
    return dict(sorted(data.items()))


def plot(source, dest):
    data = records(source)
    ids=np.array(list(data))
    if not np.all(np.diff(ids)==1):
        raise ValueError("Unexpected gap in historical iterations")
    n=np.arange(1,len(ids)+1)
    force,mae,barrier=np.array(list(data.values())).T
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'rounds.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['round','archive_iteration','best_band_fmax_eV_A','predicted_by_archive_iteration','next_frame_force_mae_eV_A','barrier_eV'])
        for j,i in enumerate(ids):
            w.writerow([n[j],i,force[j],i-1 if j else '',mae[j] if j else '',barrier[j]])
    conf=[('fmax',n,force,'Maximum NEB force (eV/Å)','NN-BAX round','Best band in each round','#096a83'),
          ('next_frame_force_mae',n[1:]-1,mae[1:],'Force-component MAE (eV/Å)','Model round N','Model N on the next round’s DFT frame','#8a4372')]
    for key,x,y,ylab,xlab,title,color in conf:
        fig,ax=plt.subplots(figsize=(7.6,4.15),layout='constrained')
        ax.plot(x,y,'o-',color=color,lw=1.8,ms=4.8)
        ax.set(xlabel=xlab,ylabel=ylab,title=title,ylim=(0,np.max(y)*1.19))
        ax.set_xlim(0.3,n[-1]+1)
        if key=='fmax':
            ax.axhline(.02,ls='--',lw=1.2,color='#303944',label='0.020 eV/Å stopping target')
            ax.legend(frameon=False,loc='upper left')
        ax.text(.99,.97, f'Latest  {y[-1]:.4f}',transform=ax.transAxes,va='top',ha='right',color=color)
        ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='y',alpha=.17);ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        for ext in ('png','pdf'): fig.savefig(dest/f'{key}.{ext}',dpi=200)
        plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('metrics',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    plot(args.metrics,args.output)

"""Run the isolated original-UMA audit or successive random-image NN-BAX rounds."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import pickle
import random
import subprocess
import time
import xml.etree.ElementTree as ET

from ase.io import read
from ase.geometry import find_mic
import numpy as np

from water_band import commit_json, frozen_indices
from plot_audit import compare

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ["WATER_WORK"])
ARCHIVE = Path(os.environ["WATER_HISTORY"])
INFER = os.environ["WATER_INFERENCE"]
BASE = ARCHIVE / "models/facebook_UMA/checkpoints/uma-s-1p2.pt"
REF = WORK / "data/seed_structures/final_dft_neb_path.traj"
ENDS = WORK / "data/seed_structures/final_dft_endpoints_initial_final.traj"
TAG = "uma_s_bs2_best_idpp15_bax_loop"
OLD = ARCHIVE / "runs"


def run(stage, cmd, out, extra=None):
    started = time.time()
    env = os.environ | (extra or {})
    print(stage, *cmd, flush=True)
    result = subprocess.run(list(map(str,cmd)), cwd=WORK, env=env)
    with (out / "timing.jsonl").open("a") as f:
        f.write(json.dumps(dict(stage=stage, start=started, elapsed_s=time.time()-started,
                                status=result.returncode, job=os.environ["SLURM_JOB_ID"]))+"\n")
    result.check_returncode()


def checkpoint(project, iteration):
    files = list((project/"checkpoints"/f"iter_{iteration}").glob("*/checkpoints/final/inference_ckpt_no_stress.pt"))
    if len(files) != 1:
        raise RuntimeError(f"Expected one completed checkpoint for {iteration}, found {files}")
    return files[0]


def model(stage, ckpt, source, dest, out):
    done = dest/"result.json" if stage == "band" else dest
    if not done.exists():
        run(stage, [INFER,HERE/"water_band.py",stage,ckpt,source,dest],out)


def oracle(out, n, indices):
    traj = out/"best.traj"
    manifest = out/"vasp_sp_selected_images.json"
    prefix = [INFER,WORK/"scripts/prepare_vasp_batch.py","--iter",n,"--run-dir",out]
    if not manifest.exists():
        run("prepare_dft",prefix+["--source-path",traj,"--image-indices",",".join(map(str,indices))],out)
    members = json.loads(manifest.read_text())["members"]
    assert [m["image_index"] for m in members] == indices
    label = out/"oracle.extxyz"
    if not label.exists():
        run("vasp",["bash",WORK/"scripts/run_vasp_batch_inside_allocation.sh",n],out,
            {"VASP_MANIFEST":str(manifest),"VASP_MAX_CONCURRENT":str(min(4,len(indices)))})
        for m in members:
            xml = ET.parse(Path(m["vasp_dir"])/"vasprun.xml").getroot()
            limit = int(xml.find(".//parameters//i[@name='NELM']").text)
            steps = xml.findall("calculation")
            if len(steps)!=1 or not 0<len(steps[0].findall("scstep"))<limit:
                raise RuntimeError(f"Electronic convergence needs review in {m['vasp_dir']}")
        run("collect", [INFER,WORK/"scripts/collect_vasp_batch.py","--iter",n,"--run-dir",out,
                        "--output-prefix","oracle","--no-publish","--bottom-zinc-layers",2],out)
    source = read(traj,":")
    labels = read(label,":")
    assert len(labels) == len(indices)
    for a,i in zip(labels,indices):
        b=source[i]
        assert np.array_equal(a.numbers,b.numbers) and np.allclose(a.cell,b.cell)
        assert find_mic(a.positions-b.positions,b.cell,b.pbc)[1].max()<2e-4
        assert np.array_equal(frozen_indices(a),frozen_indices(b))
    return label


def baseline(out):
    fitted=checkpoint(ARCHIVE,1227)
    for name,ck in [("original",BASE),("round28",fitted)]:
        model("audit",ck,REF,out/f"{name}_on_dft_band.csv",out)
    compare(out/"original_on_dft_band.csv",out/"round28_on_dft_band.csv",out/"dft_path_comparison")
    model("band",BASE,ENDS,out,out)
    label=oracle(out,0,list(range(9)))
    for name,ck in [("original",BASE),("round28",fitted)]:
        model("audit",ck,label,out/f"{name}_on_original_band.csv",out)
    compare(out/"original_on_original_band.csv",out/"round28_on_original_band.csv",out/"original_path_comparison")
    commit_json(out/"completed.json",{"dft_images":9})


def random_interior(n):
    # Replay the saved July RNG state; each branch round consumes exactly one draw.
    rng=random.Random()
    with (OLD/f"{TAG}_rng.pkl").open("rb") as f:
        rng.setstate(pickle.load(f))
    return [rng.choice(range(1,8)) for _ in range(n-1228+1)][-1]


def training_data(n):
    prior=[OLD/f"iter_{i}"/"dft_labeled_selected.extxyz" for i in range(1200,1228)]
    prior.extend(WORK/"runs"/f"iter_{i}"/"oracle.extxyz" for i in range(1228,n))
    dest=Path(os.environ["BAX_ACQUIRED_DIR"])/"acquired_all.extxyz"
    dest.parent.mkdir(exist_ok=True,parents=True)
    tmp=dest.with_suffix(".partial")
    with tmp.open("wb") as f:
        for p in prior:
            if len(read(p,":"))!=1:
                raise ValueError(f"Expected exactly one acquired frame in {p}")
            f.write(p.read_bytes().rstrip()+b"\n")
    os.replace(tmp,dest)


def advance(out):
    for n in range(1228,1300):
        d=WORK/"runs"/f"iter_{n}"
        d.mkdir(exist_ok=True)
        if not (d/"round.json").exists():
            end=int(os.environ.get("SLURM_JOB_END_TIME","0"))
            if end and end-time.time()<5400:
                # Between rounds all acquired labels and metrics are durable. The new
                # allocation starts only after this process releases its lock.
                launcher=os.environ.get("WATER_CONTINUATION_LAUNCHER") or (HERE.parent/"pm.slurm")
                if Path(launcher).is_file():
                    job=os.environ["SLURM_JOB_ID"]
                    args=["sbatch","--parsable",f"--dependency=afterok:{job}","--kill-on-invalid-dep=yes",
                          "-J","water7cont","-o",str(HERE.parent/"continuation-%j.log"),launcher,"continuation"]
                    record=out/f"successor-{job}.json"
                    if not record.exists():
                        nxt=subprocess.check_output(args,text=True).strip().split(";")[0]
                        commit_json(record,{"after":job,"next":nxt,"next_iteration":n})
                    return
            training_data(n)
            dataset=WORK/"data/fairchem_lmdb"/f"iter_{n}"
            if not (dataset/"uma_sm_finetune_template.yaml").is_file():
                run("dataset",["bash","scripts/create_fairchem_paper_bax_dataset.sh",n],d)
            if not list((WORK/"checkpoints"/f"iter_{n}").glob("*/checkpoints/final/inference_ckpt_no_stress.pt")):
                run("train",["bash","scripts/finetune_uma_s_bs2_best_no_validation_bax_iter.sh",n],d)
            ck=checkpoint(WORK,n)
            model("band",ck,ENDS,d,d)
            index=random_interior(n)
            label=oracle(d,n,[index])
            previous=checkpoint(ARCHIVE if n==1228 else WORK,n-1)
            report=d/"previous_model.csv"
            model("audit",previous,label,report,d)
            row=next(csv.DictReader(report.open()))
            m=int(row["mobile_atoms"])*3
            ferr=float(row["force_mae_eV_A"])
            energy=abs(float(row["dft_eV"])-float(row["model_eV"]))
            combined=(energy+m*ferr)/(1+m)
            result=json.loads((d/"result.json").read_text())
            commit_json(d/"round.json", dict(iteration=n, selection=index, force_mae_eV_A=ferr,
                        combined_mae=combined, meets_gate=combined<0.1 and result["fmax_eV_A"]<0.02,**result))
        current=json.loads((d/"round.json").read_text())
        prev=d.parent/f"iter_{n-1}"/"round.json"
        if current["meets_gate"] and prev.exists() and json.loads(prev.read_text())["meets_gate"]:
            final=checkpoint(WORK,n)
            model("audit",final,REF,d/"final_on_dft_band.csv",d)
            # All-image physical validation of the final path is held out of subsequent training.
            audit=d/"full_path_audit"
            audit.mkdir(exist_ok=True)
            if not (audit/"best.traj").exists():
                (audit/"best.traj").symlink_to(d/"best.traj")
            lab=oracle(audit,n,list(range(9)))
            model("audit",final,lab,audit/"final_on_final_band.csv",audit)
            model("audit",BASE,lab,audit/"original_on_final_band.csv",audit)
            compare(audit/"original_on_final_band.csv",audit/"final_on_final_band.csv",audit/"final_path_comparison")
            commit_json(out/"completed.json",{"iteration":n,"two_consecutive":True})
            return
    raise RuntimeError("Historical campaign limit of 100 total rounds reached; inspect before extending")


if __name__=="__main__":
    mode=argparse.ArgumentParser()
    mode.add_argument("mode",choices=["baseline","continuation"])
    action=mode.parse_args().mode
    dest=WORK/"runs"/action
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/"writer.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (dest/"completed.json").exists():
            (baseline if action=="baseline" else advance)(dest)

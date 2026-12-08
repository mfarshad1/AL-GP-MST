from pathlib import Path
import json
import os
import numpy as np
import hb_worker as md

NREP = 10

def run_replica(root,g,r):

    points = np.load(root/"grid_points.npy")

    md.N = 50
    md.NSLOTS = int(os.environ.get("NSLOTS",4))
    md.EQ_PS = 10.0
    md.PROD_PS = 40.0

    replica = root/f"REP_{r:02d}"

    original = md.modify_mdp

    offset = 2000000 if root.name.startswith("FULLGRID") else 3000000

    def modify(text,changes):
        changes = dict(changes)
        changes["gen_seed"] = str(offset+10*g+r)
        return original(text,changes)

    md.modify_mdp = modify

    try:
        info = md.check_inputs()
        info["dt"] = 0.001
        info["steps"] = 50000

        return md.window(replica,points,g,info,parent=None)

    finally:
        md.modify_mdp = original


def aggregate(root,g):

    results = []

    for r in range(1,NREP+1):

        w = root/f"REP_{r:02d}"/"windows"/f"node_{g:04d}"

        if not (w/"DONE").exists():
            return False

        results.append(json.loads(
            (w/"force.json").read_text()
        ))

    F = np.asarray([
        d["gradient_center_kj_mol_nm"]
        for d in results
    ])

    assert F.shape == (10,2)
    assert np.isfinite(F).all()

    center = np.load(root/"grid_points.npy")[g]

    assert all(
        np.allclose(d["center_nm"],center)
        for d in results
    )

    result = {
        "node":int(g),
        "center_nm":center.tolist(),
        "gradient_center_kj_mol_nm":F.mean(0).tolist(),
        "replica_sem_kj_mol_nm":(
            F.std(0,ddof=1)/np.sqrt(NREP)
        ).tolist(),
        "replica_gradients":F.tolist(),
        "replicas":NREP,
        "eq_ps":10,
        "production_ps":40,
        "total_md_ps":500,
        "n_samples":sum(d["n_samples"] for d in results),
        "max_abs_center_drift_nm":max(
            d["max_abs_center_drift_nm"] for d in results
        )
    }

    out = root/"windows"/f"node_{g:04d}"
    out.mkdir(parents=True,exist_ok=True)

    tmp = out/"force.tmp"
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(out/"force.json")
    (out/"DONE").touch()

    return True

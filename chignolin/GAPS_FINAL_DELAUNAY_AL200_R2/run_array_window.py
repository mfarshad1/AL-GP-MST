from pathlib import Path
import os
import json
import numpy as np
import hb_worker as md

root = Path.cwd()
batch = Path(os.environ["BATCH_DIR"])

request = json.loads(
    (batch/"request.json").read_text()
)

g = int(request["nodes"][
    int(os.environ["SGE_TASK_ID"])-1
])

try:

    md.N = 50
    md.NSLOTS = int(os.environ["NSLOTS"])
    md.EQ_PS = 10.0
    md.PROD_PS = 40.0

    original = md.modify_mdp

    def modify(text,changes):
        changes = dict(changes)
        changes["gen_seed"] = str(6000000+g)
        return original(text,changes)

    md.modify_mdp = modify

    points = np.load(root/"grid_points.npy")

    info = md.check_inputs()
    info["dt"] = 0.001
    info["steps"] = 50000

    md.window(root,points,g,info,parent=None)

    w = root/"windows"/f"node_{g:04d}"

    a = np.loadtxt(
        w/"CV_SAMPLES",comments="#"
    )

    t = a[:,0]-a[0,0]

    prod = a[t>=10.0-1e-8,1:3]

    F = np.asarray(md.KAPPA)*(points[g]-prod)

    blocks = np.array([
        b.mean(axis=0)
        for b in np.array_split(F,5)
    ])

    covariance = np.cov(
        blocks,rowvar=False,ddof=1
    )/len(blocks)

    result = {
        "node":g,
        "replicas":1,
        "eq_ps":10,
        "production_ps":40,
        "blocks":5,
        "block_gradients":blocks.tolist(),
        "gradient_covariance":covariance.tolist()
    }

    tmp = w/"force_covariance.tmp"
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(w/"force_covariance.json")

    print("SINGLE REPLICA COMPLETE",g,flush=True)

except Exception as e:
    (batch/f"FAILED_{g:04d}").write_text(repr(e))
    raise

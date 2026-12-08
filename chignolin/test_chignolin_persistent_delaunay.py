from pathlib import Path
import os
import ast
import json
import csv
import time
import numpy as np

BASE = Path.cwd()


STEP = {
    1:70,
    2:87,
    3:100,
    4:110,
    5:140,
    6:156,
    7:175,
    8:190,
    9:200
}[int(os.environ["SGE_TASK_ID"])]

ROOT = BASE/"GAPS_FINAL_DELAUNAY_AL200_R1"
OUT = BASE/"PERSISTENT_DELAUNAY_TEST_R1"/f"AL{STEP}"
OUT.mkdir(parents=True,exist_ok=True)

os.chdir(ROOT)

import sys
sys.path.insert(0,str(ROOT))

import online_delaunay_gp as online
import chignolin_gaps_array as ch
import gaps_gp as gp

ch.N = 50
ch.ALL_SUPPORT = set(map(int,online.physical))
ch.VALIDATION = set(map(int,np.load("validation_nodes.npy")))
ch.SUPPORT = ch.ALL_SUPPORT-ch.VALIDATION

xy = online.xy

with np.load(f"analysis/step_{STEP:02d}.npz") as d:
    paid = np.sort(d["paid_nodes"].astype(int))
    anchor = int(d["anchor"])
    original = d["mean_kbt"].ravel().copy()

with np.load("analysis/step_70.npz") as d:
    common = d["paid_nodes"].astype(int)

with np.load(
    BASE/"FIGURES_10REP/HB_MBAR_reference_10REP.npz"
) as d:
    nodes = d["nodes"].astype(int)
    ref = np.full(len(xy),np.nan)
    ref[nodes] = d["mbar"].ravel()

val = np.array(sorted(ch.VALIDATION))

assert not np.intersect1d(paid,val).size
assert np.isin(common,paid).all()

def rmse(a,b):
    return float(np.std(np.asarray(a)-np.asarray(b)))

# ------------------------------------------------------------
# Graph construction
# ------------------------------------------------------------

S = set(map(int,paid))
native_neighbors = online.native_neighbors

native = {
    g:set(h for h in native_neighbors(g) if h in S)
    for g in S
}

delaunay = {
    g:set(hs)
    for g,hs in online.geometric_graph(paid).items()
}

hybrid = {
    g:native[g] | delaunay[g]
    for g in S
}

# ------------------------------------------------------------

# ============================================================
# Persistent historical Delaunay graph
# ============================================================

persistent = {g:set() for g in S}

previous_paid = set()

historical_edges = set()

def connected(adj):

    first = next(iter(adj))
    seen = {first}
    pending = [first]

    while pending:

        g = pending.pop()

        for h in adj[g]:

            if h not in seen:
                seen.add(h)
                pending.append(h)

    return len(seen)==len(adj)

for k in range(STEP+1):

    with np.load(
        ROOT/"analysis"/f"step_{k:02d}.npz"
    ) as d:

        pp = np.sort(
            d["paid_nodes"].astype(int)
        )

    current = set(map(int,pp))

    assert previous_paid <= current
    assert current <= S

    previous_paid = current

    adj = None

    if (
        len(pp)>=3 and
        np.linalg.matrix_rank(
            xy[pp]-xy[pp].mean(axis=0)
        )>=2
    ):

        candidate = online.geometric_graph(pp)

        if connected(candidate):
            adj = candidate

    # Match the online fallback during initialization
    # or whenever the Delaunay graph is disconnected.

    if adj is None:

        adj = {
            g:[
                h for h in native_neighbors(g)
                if h in current
            ]
            for g in current
        }

    assert connected(adj)

    for g,hs in adj.items():

        for h in hs:

            edge = tuple(sorted((int(g),int(h))))

            historical_edges.add(edge)

    if k%10==0 or k==STEP:

        print(
            "HISTORICAL GRAPH",
            "AL",k,
            "nodes",len(pp),
            "retained_edges",len(historical_edges),
            flush=True
        )

assert previous_paid==S

for g,h in historical_edges:

    persistent[g].add(h)
    persistent[h].add(g)

assert connected(persistent)

current_edges = {
    tuple(sorted((int(g),int(h))))
    for g,hs in delaunay.items()
    for h in hs
}

print("Current Delaunay edges:",len(current_edges))
print("Persistent edges:",len(historical_edges))

print(
    "Historical edges restored:",
    len(historical_edges-current_edges),
    flush=True
)

# Original GLS integration
# ------------------------------------------------------------

source = (ROOT/"gls_source.py").read_text()
tree = ast.parse(source)

fn = next(
    n for n in tree.body
    if isinstance(n,ast.FunctionDef)
    and n.name=="integrate_gls"
)

gls_source = ast.get_source_segment(source,fn)

# Distance-dependent model for additional edge discrepancy.
# The force covariance contribution remains unchanged.

weighted_source = gls_source.replace(
    "def integrate_gls(",
    "def integrate_weighted_gls("
)

old = "V = edge_cov+tau2*np.eye(m)"

assert old in weighted_source

weighted_source = weighted_source.replace(
    old,
    """
    lengths = np.array([
        np.linalg.norm(xy[h]-xy[g])
        for g,h in edges
    ])

    h0 = np.min(np.diff(np.unique(xy[:,0])))

    assert h0 > 0

    # Additional discrepancy variance grows with edge length.
    factors = np.maximum(1.0,(lengths/h0)**2)

    effective_dof = (
        np.sum(factors)
        -np.sum(factors*np.sum(Q**2,axis=1))
    )

    tau2 = max(
        (residual@residual-expected)
        /max(effective_dof,1.0),
        floor**2
    )

    V = edge_cov+tau2*np.diag(factors)
    """
)

exec(
    compile(
        weighted_source,
        "<weighted_gls>","exec"
    ),
    online.__dict__
)

# ------------------------------------------------------------
# Original GP with fixed covariance scale = 1
# ------------------------------------------------------------

source = (
    ROOT/"online_delaunay_gp.py"
).read_text()

tree = ast.parse(source)

fn = next(
    n for n in tree.body
    if isinstance(n,ast.FunctionDef)
    and n.name=="setup_online_ml"
)

setup = ast.get_source_segment(source,fn)

old = '''scale = gpflow.Parameter(
            1.0,transform=gpflow.utilities.positive()
        )'''

assert old in setup

setup = setup.replace(
    old,
    "scale = gpflow.Parameter(1.0,trainable=False)"
)

exec(
    compile(setup,"<fixed_scale_gp>","exec"),
    online.__dict__
)

xmu,xsd = gp.standardize_fit(
    xy[sorted(ch.ALL_SUPPORT)]
)

Xs = gp.standardize_apply(xy,xmu,xsd)


methods = [
    ("Persistent_Delaunay",persistent,False)
]

# Obtain a matched conventional baseline at later checkpoints.
if STEP in (175,190,200):

    methods.append(
        ("Delaunay",delaunay,False)
    )

rows = []

print("AL step:",STEP)
print("Paid nodes:",len(paid))
print("Online validation RMSE:",
      rmse(original[val],ref[val]))

for name,adj,weighted in methods:

    print(f"\n===== {name} =====",flush=True)

    t0 = time.perf_counter()

    try:
        ch.neighbors = lambda g: sorted(adj[int(g)])

        solver = (
            online.integrate_weighted_gls
            if weighted else
            online.integrate_gls
        )

        pp,energy,cov = solver(paid,anchor)

    finally:
        ch.neighbors = native_neighbors

    np.testing.assert_array_equal(pp,paid)

    energy -= energy[np.where(pp==anchor)[0][0]]

    online.state.update({
        "paid":pp,
        "energy":energy,
        "covariance":cov,
        "anchor":anchor
    })

    lookup = {
        g:i for i,g in enumerate(pp)
    }

    common_energy = np.array([
        energy[lookup[g]] for g in common
    ])

    energy_rmse = rmse(energy,ref[paid])
    common_rmse = rmse(common_energy,ref[common])

    print("Integrated RMSE:",energy_rmse)
    print("Common-node RMSE:",common_rmse)

    # Reuse precisely the original kernel and fitting method.

    try:
        gp.tf.keras.utils.set_random_seed(2028)

        ym,ys = gp.y_fit(energy)
        gpc = online.setup_online_ml()

        model = gpc[2](
            Xs[pp],(energy-ym)/ys,
            "plain",ch.KERNEL,True,ch.STEP_ITERS,
            m_prev=None
        )

        mu,sigma = gpc[3](model,Xs)

        pred = gp.z2y(mu,ym,ys)
        sigma = sigma*ys

        result = {
            "AL":STEP,
            "Method":name,
            "Paid":len(pp),
            "Edges":sum(map(len,adj.values()))//2,
            "Integrated_RMSE":energy_rmse,
            "Common_node_RMSE":common_rmse,
            "Training_RMSE":gp.rmse(energy,pred[pp]),
            "Validation_RMSE":rmse(pred[val],ref[val]),
            "Global_RMSE":rmse(pred[nodes],ref[nodes]),
            "Original_validation_RMSE":rmse(
                original[val],ref[val]
            ),
            "Elapsed_seconds":time.perf_counter()-t0
        }

        np.savez_compressed(
            OUT/f"{name}.npz",
            paid_nodes=pp,
            integrated_energies=energy,
            mean_kbt=pred,
            sigma_kbt=sigma,
            common_nodes=common,
            common_energies=common_energy,
            validation_nodes=val,
            covariance_scale=1.0
        )

        rows.append(result)

        with (OUT/"comparison.csv").open("w") as f:
            writer = csv.DictWriter(
                f,fieldnames=list(result)
            )
            writer.writeheader()
            writer.writerows(rows)

        print(json.dumps(result,indent=2),flush=True)

    except Exception as e:
        print("GP FAILED:",repr(e),flush=True)

print("ANALYSIS COMPLETE",flush=True)

from pathlib import Path
import numpy as np
import chignolin_gaps_array as ch
import hb_worker as md

root = Path.cwd()

ch.N = 50
ch.AL_STEPS = 200
ch.SEED = 2029
ch.AL_BATCH = 5
ch.EQ_PS = 10.0
ch.PROD_PS = 40.0

ch.POINTS = np.load(root/"grid_points.npy")

ch.SUPPORT = set(np.loadtxt(
    root/"supported_nodes.txt",dtype=int
).tolist())

def domain(info):
    axis = np.linspace(0.25,1.40,50)
    return ch.POINTS,axis,axis

def seed_nodes():

    runs = []

    # Find connected straight horizontal or vertical lines.
    for direction in range(2):

        for i in range(50):

            run = []

            for j in range(50):

                g = i*50+j if direction==0 else j*50+i

                if g in ch.SUPPORT:
                    run.append(g)
                else:
                    if run:
                        runs.append(run)
                    run = []

            if run:
                runs.append(run)

    return max(runs,key=len)

ch.domain = domain
ch.seed_nodes = seed_nodes

# Reserve validation nodes before starting MD.
import sys

initial = list(seed_nodes())
physical = set(ch.SUPPORT)
allowed = set(physical)

validation = np.load(
    root/"validation_nodes.npy"
).astype(int).tolist()

allowed = physical-set(validation)

assert len(validation)==261
assert not set(initial).intersection(validation)
ch.ensure_connected(allowed)

ch.ALL_SUPPORT = physical
ch.SUPPORT = allowed
ch.VALIDATION = set(validation)
ch.seed_nodes = lambda: initial.copy()

np.save("validation_nodes.npy",sorted(validation))
np.save("training_allowed_nodes.npy",sorted(allowed))

print("Physical nodes:",len(physical))
print("Validation nodes:",len(validation))
print("Sampling-eligible nodes:",len(allowed))
print("Initialization nodes:",len(initial))

if "--prepare-only" in sys.argv:
    sys.exit(0)

info = md.check_inputs()
info["dt"] = 0.001
info["steps"] = 50000

ch.ensure_connected(ch.SUPPORT)

print("Supported nodes:",len(ch.SUPPORT))
print("Initialization nodes:",len(seed_nodes()))

import online_delaunay_gp
online_delaunay_gp.install()

import replay_existing_windows
replay_existing_windows.install()

ch.worker_full(root,info)

from pathlib import Path
import sys
import heapq
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import MaxNLocator


root = Path.cwd()

REP = int(sys.argv[1])
assert REP in (3,4)
gaps = root/f"GAPS_FINAL_DELAUNAY_AL200_R{REP}"
covdir = gaps/"analysis"

out = root/"FIGURES_FINAL_AL200_ADPstyle_LARGE"
out.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family":"Arial",
    "xtick.labelsize":17,
    "ytick.labelsize":17,
    "font.size":17,
    "axes.labelsize":19,
    "axes.titlesize":19,
    "legend.fontsize":15,
    "axes.linewidth":1.3,
    "xtick.direction":"out",
    "ytick.direction":"out",
    "pdf.fonttype":42
})

step = 200

with np.load(covdir/"step_200.npz") as d:
    paid = d["paid_nodes"].astype(int)
    pred = d["mean_kbt"].ravel().copy()
    anchor = int(d["anchor"])

with np.load(
    covdir/"final_integrated_energies.npz"
) as d:
    integrated = dict(zip(
        d["paid_nodes"].astype(int),
        d["integrated_energies"].ravel()
    ))

energy = np.array([integrated[g] for g in paid])

xy = np.load(gaps/"grid_points.npy")

validation = np.load(
    gaps/"validation_nodes.npy"
).astype(int)

assert not np.intersect1d(paid,validation).size

with np.load(
    root/"FIGURES_10REP/HB_MBAR_reference_10REP.npz"
) as d:
    nodes = d["nodes"].astype(int)
    mbar_values = d["mbar"].ravel()

mbar = np.full(len(xy),np.nan)
mbar[nodes] = mbar_values
mbar -= np.nanmin(mbar)

pred -= np.mean(pred[nodes]-mbar[nodes])
energy -= np.mean(energy-pred[paid])

full = mbar.copy()

# Collect queried nodes through the selected AL step.
queried = set()

for k in range(1,step+1):

    with np.load(
        gaps/"analysis"/f"step_{k:02d}.npz"
    ) as d:

        queried.update(
            map(int,d["selected_nodes"])
        )

queried = np.array(
    sorted(queried.intersection(set(paid))),
    dtype=int
)

# Construct a geometric shortest-path tree
# through the existing paid network.
S = set(paid)

def neighbors(g):

    i,j = divmod(int(g),50)

    return [
        (i+di)*50+j+dj
        for di in (-1,0,1)
        for dj in (-1,0,1)
        if (di or dj)
        and 0<=i+di<50
        and 0<=j+dj<50
    ]

dist = {anchor:0.0}
parent = {}
queue = [(0.0,anchor)]

while queue:

    cost,g = heapq.heappop(queue)

    if cost != dist[g]:
        continue

    for h in neighbors(g):

        if h not in S:
            continue

        new = cost+np.linalg.norm(xy[h]-xy[g])

        if new < dist.get(h,np.inf):

            dist[h] = new
            parent[h] = g

            heapq.heappush(queue,(new,h))

assert len(dist)==len(paid)

segments = [
    [xy[g],xy[h]]
    for h,g in parent.items()
]

# Grid coordinates.
x = np.unique(xy[:,0])
y = np.unique(xy[:,1])

def grid_map(values,indices):

    z = np.full((len(y),len(x)),np.nan)

    ix = np.searchsorted(x,xy[indices,0])
    iy = np.searchsorted(y,xy[indices,1])

    z[iy,ix] = values

    return z

vmin = float(np.nanmin(mbar))
vmax = float(np.nanmax(mbar))

fig,axes = plt.subplots(
    2,3,figsize=(15,9),
    constrained_layout=False
)

A,B,C,D,E,F = axes.flat

def landscape(ax,values,indices,title):

    im = ax.pcolormesh(
        x,y,
        grid_map(values,indices),
        shading="nearest",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax
    )

    ax.set_title(title)
    ax.set_aspect("equal")
    ax.set_xlim(x.min(),x.max())
    ax.set_ylim(y.min(),y.max())

    ax.set_xlabel("Asp3N–Gly7O (nm)")
    ax.set_ylabel("Asp3N–Thr8O (nm)")

    return im


# Construct a genuine MST over neighboring paid nodes.
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree

with np.load(gaps / "analysis/step_200.npz") as z:
    coords = z["hb_coordinates_nm"]
    paid_ids = np.asarray(z["paid_nodes"], dtype=int)

with np.load(gaps / "analysis/step_00.npz") as z:
    seeds = np.asarray(z["paid_nodes"], dtype=int)

lookup = {int(g): i for i, g in enumerate(paid_ids)}
rr, cc, ww = [], [], []
seed_edges = {
    tuple(sorted((int(a), int(b))))
    for a, b in zip(seeds[:-1], seeds[1:])
}

for g in paid_ids:
    i, j = divmod(int(g), 50)

    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if not (di or dj):
                continue
            if not (0 <= i+di < 50 and 0 <= j+dj < 50):
                continue

            h = (i+di)*50 + j+dj
            if h in lookup:
                rr.append(lookup[int(g)])
                cc.append(lookup[h])
                w = np.linalg.norm(coords[g]-coords[h])
                if tuple(sorted((int(g), h))) in seed_edges:
                    w *= 0.1
                ww.append(w)

G = coo_matrix(
    (ww, (rr, cc)),
    shape=(len(paid_ids), len(paid_ids))
).tocsr()

T = minimum_spanning_tree(G).tocoo()

assert T.nnz == len(paid_ids)-1
tree_edges = {
    tuple(sorted((int(paid_ids[i]), int(paid_ids[j]))))
    for i, j in zip(T.row, T.col)
}
assert seed_edges.issubset(tree_edges)
print("Initialization edges preserved:", len(seed_edges))


segments = [
    coords[[paid_ids[i], paid_ids[j]]]
    for i, j in zip(T.row, T.col)
]

seed_segments = [
    coords[[a, b]]
    for a, b in zip(seeds[:-1], seeds[1:])
]

print("CHECK PASS: paid nodes =", len(paid_ids))
print("MST edges =", T.nnz)
print("Initialization nodes =", len(seeds))


# (a) Sampling network.
im = landscape(
    A,pred[nodes],nodes,
    r"$F^{\mathrm{GP}}$ + adaptive network"
)

A.add_collection(
    LineCollection(
        segments,
        colors="white",
        linewidths=0.7,
        alpha=0.85
    )
)




A.scatter(
    xy[queried,0],xy[queried,1],
    s=8,c="#FF9800",
    edgecolors="black",
    linewidths=0.30,
    zorder=5
)

# (b) Force-integrated training energies.
landscape(
    B,energy,paid,
    r"$F^{\mathrm{graph}}$ (paid nodes)"
)


# (c) Four-replica held-out learning curve.

errors = []
costs = []
steps = np.arange(201)

for rep in range(1,5):

    campaign = root/f"GAPS_FINAL_DELAUNAY_AL200_R{rep}"

    val = np.load(
        campaign/"validation_nodes.npy"
    ).astype(int)

    err = []
    cost = []

    for k in steps:

        with np.load(
            campaign/"analysis"/f"step_{k:02d}.npz"
        ) as d:

            mu = d["mean_kbt"].ravel()
            pp = np.unique(d["paid_nodes"])

        assert not np.intersect1d(pp,val).size

        err.append(np.std(mu[val]-mbar[val]))
        cost.append(len(pp))

    errors.append(err)
    costs.append(cost)

errors = np.asarray(errors)
costs = np.asarray(costs)

rmse_mean = errors.mean(axis=0)
rmse_sd = errors.std(axis=0,ddof=1)

cost_mean = costs.mean(axis=0)
cost_sd = costs.std(axis=0,ddof=1)

for curve in errors:
    C.plot(
        steps,curve,
        color="#0072B2",
        alpha=0.18,lw=0.8
    )

C.fill_between(
    steps,
    np.maximum(0,rmse_mean-rmse_sd),
    rmse_mean+rmse_sd,
    color="#0072B2",
    alpha=0.18
)

C.plot(
    steps,rmse_mean,
    color="#0072B2",
    lw=2.5,
    label=r"Mean $\pm$ SD"
)

C.set_title("")
C.set_xlabel("AL step")
C.set_ylabel(r"Validation RMSE ($k_{\mathrm{B}}T$)")
C.set_ylim(bottom=-0.12)
C.set_xlim(-4,204)
C.legend(loc="upper right",frameon=False)

Cr = C.twinx()

Cr.plot(
    steps,cost_mean,
    color="#9467BD",lw=2
)

Cr.fill_between(
    steps,
    cost_mean-cost_sd,
    cost_mean+cost_sd,
    color="#9467BD",
    alpha=0.15
)

Cr.set_ylabel("MST",color="#9467BD")
Cr.tick_params(axis="y",colors="#9467BD")
Cr.set_ylim(bottom=-30)

# (d) Full-grid force reference.
landscape(
    D,full[nodes],nodes,
    r"$F^{\mathrm{Ref}}$"
)

# (e) GAPS prediction.
landscape(
    E,pred[nodes],nodes,
    r"$F^{\mathrm{GP}}$"
)


# (f) Three neighboring diagonal cross sections.
from matplotlib.lines import Line2D

sums = xy[nodes].sum(axis=1)
levels = np.unique(np.round(sums,8))

mid = int(np.argmin(abs(levels-0.969)))
offsets = [0]

colors = ["#E69F00"]

for offset,color in zip(offsets,colors):

    level = levels[mid+offset]

    section = nodes[
        np.isclose(sums,level,atol=1e-7)
    ]

    section = section[
        np.argsort(xy[section,0])
    ]

    assert len(section)>=2

    for ax in [D,E]:
        ax.plot(
            xy[section,0],
            xy[section,1],
            color=color,
            ls="--",lw=1.1
        )

    F.plot(
        xy[section,0],full[section],
        color="black",lw=2.8
    )

    F.plot(
        xy[section,0],pred[section],
        color="#0072B2",ls="--",lw=2.8
    )

    print("Slice:",round(level,4),"nm")
    print("Slice RMSE:",
          np.std(pred[section]-full[section]))

F.set_title("")
F.set_xlabel("Asp3N–Gly7O (nm)")
F.set_ylabel(r"$F$ ($k_{\mathrm{B}}T$)")

F.legend(
    handles=[
        Line2D([0],[0],color="black",lw=2,label="Ref"),
        Line2D([0],[0],color="#0072B2",lw=2.8,ls="--",label="GP")
    ],
    loc="upper center",
    ncol=2,frameon=False
)

# Match the alanine dipeptide layout.
fig.set_size_inches(15,9)

fig.subplots_adjust(
    left=0.075,right=0.91,
    bottom=0.085,top=0.91,
    wspace=0.48,hspace=0.38
)

for label,ax in zip("ABCDEF",axes.flat):

    ax.text(
        0.015,0.985,label,
        transform=ax.transAxes,
        ha="left",va="top",
        fontsize=24,fontweight="bold",
        bbox=dict(
            facecolor="white",
            edgecolor="none",
            alpha=0.75,pad=1
        )
    )

# Suppress duplicated axis labels.
for ax in [A,B]:
    ax.set_xlabel("")
    ax.set_xticklabels([])

for ax in [B,E]:
    ax.set_ylabel("")
    ax.set_yticklabels([])

C.yaxis.label.set_color("#0072B2")
C.tick_params(axis="y",labelcolor="#0072B2")

# Vertical colorbar centered between columns 1 and 2.

# Thin the paid-node cells in panel B by 25%.
from matplotlib.collections import PolyCollection, QuadMesh

dx = 0.75*np.median(np.diff(x))
dy = 0.75*np.median(np.diff(y))

vertices = [
    [
        (px-dx/2, py-dy/2),
        (px+dx/2, py-dy/2),
        (px+dx/2, py+dy/2),
        (px-dx/2, py+dy/2)
    ]
    for px,py in xy[paid]
]

for collection in list(B.collections):
    if isinstance(collection, QuadMesh):
        collection.remove()

cells = PolyCollection(
    vertices,
    array=np.asarray(energy),
    cmap=im.cmap,
    norm=im.norm,
    edgecolors="none",
    linewidths=0
)

B.add_collection(cells)

# Remove legends from panels C and F.
for ax in [C, Cr, F]:
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()

C.set_box_aspect(1)

fig.canvas.draw()

pa = A.get_position()
pb = B.get_position()
pd = D.get_position()

cx = 0.5*(pa.x1+pb.x0)-0.012
cy = 0.5*(pa.y1+pd.y0)

cax = fig.add_axes([
    cx-0.006,
    cy-pa.height/2,
    0.012,
    pa.height
])

cb = fig.colorbar(
    im,cax=cax,
    orientation="vertical"
)

cb.set_label(r"$F$ ($k_{\mathrm{B}}T$)")

base = out/f"Figure_S22_Chignolin_MST_R{REP}_step_{step:02d}"

fig.savefig(
    base.with_suffix(".pdf"),
    bbox_inches="tight"
)

fig.savefig(
    base.with_suffix(".png"),
    dpi=600,bbox_inches="tight"
)

plt.close(fig)

print("AL step:",step)
print("Paid nodes:",len(paid))
print("Validation nodes:",len(validation))

print(
    "Validation RMSE:",
    np.std(pred[validation]-mbar[validation])
)

print(
    "Global RMSE:",
    np.std(pred[nodes]-mbar[nodes])
)

print("SAVED:",base)

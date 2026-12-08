from pathlib import Path
import csv
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# ============================================================
# Configuration
# ============================================================

ROOT = Path.cwd()
OUT = ROOT / "FIGURES_FINAL_4REP"
OUT.mkdir(exist_ok=True)

REPS = [1, 2, 3, 4]
REP_SHOW = 2
FINAL_AL = 100
MD_PER_WINDOW = 0.05  # ns

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 19,
    "axes.labelsize": 22,
    "axes.titlesize": 21,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 15,
    "axes.linewidth": 1.5,
    "pdf.fonttype": 42,
    "savefig.dpi": 450,
})

COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]

# ============================================================
# MBAR reference
# ============================================================

with np.load(ROOT / "FIGURES_10REP/HB_MBAR_reference_10REP.npz") as d:
    nodes = d["nodes"].astype(int).ravel()
    coords = d["coordinates_nm"]
    reference = d["mbar"].ravel().copy()

reference -= reference.min()

ref = np.full(2500, np.nan)
ref[nodes] = reference

# ============================================================
# Load four learning histories
# ============================================================

histories = {}
final_results = []
records = []

for rep in REPS:

    campaign = ROOT / f"GAPS_FINAL_DELAUNAY_AL100_R{rep}"

    val = np.load(
        campaign / "validation_nodes.npy"
    ).astype(int).ravel()

    rows = []

    for step in range(FINAL_AL + 1):

        with np.load(
            campaign / f"analysis/step_{step:02d}.npz"
        ) as d:

            pred = d["mean_kbt"].ravel()
            paid = np.unique(
                d["paid_nodes"].astype(int)
            )

        assert not np.intersect1d(paid, val).size
        assert np.isfinite(pred[nodes]).all()

        vrmse = np.std(pred[val] - ref[val])
        grmse = np.std(pred[nodes] - ref[nodes])

        rows.append([
            step, len(paid),
            len(paid) * MD_PER_WINDOW,
            vrmse, grmse
        ])

        records.append([rep] + rows[-1])

    histories[rep] = np.asarray(rows)
    final_results.append(rows[-1])

final_results = np.asarray(final_results)

# Representative final reconstruction

campaign = ROOT / f"GAPS_FINAL_DELAUNAY_AL100_R{REP_SHOW}"

with np.load(campaign / "analysis/step_100.npz") as d:

    xy = d["hb_coordinates_nm"]
    pred = d["mean_kbt"].ravel()
    paid = d["paid_nodes"].astype(int)

np.testing.assert_allclose(
    xy[nodes], coords,
    atol=1e-6
)

pred_supported = pred[nodes]

# Optimal constant offset alignment

offset = np.mean(pred_supported - reference)
gp = pred_supported - offset
error = gp - reference

vmax = np.ceil(np.percentile(reference, 99))
emax = np.ceil(
    np.percentile(np.abs(error), 99) * 10
) / 10

emax = max(emax, 0.5)

# ============================================================
# Figure
# ============================================================

fig, ax = plt.subplots(
    2, 3,
    figsize=(20, 12),
    constrained_layout=True
)

def label_panel(a, text, color="black"):
    a.text(
        0.025, 0.97, text,
        transform=a.transAxes,
        fontsize=26,
        fontweight="bold",
        va="top",
        ha="left",
        color=color,
        zorder=100
    )

def landscape(a, values, cmap, vmin, vmax, title):

    im = a.scatter(
        coords[:, 0],
        coords[:, 1],
        c=values,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        marker="s",
        s=27,
        linewidths=0,
        rasterized=True
    )

    a.set_xlabel(r"$\xi_1$ (nm)")
    a.set_ylabel(r"$\xi_2$ (nm)")
    a.set_title(title)
    a.set_aspect("equal")

    a.xaxis.set_major_locator(MaxNLocator(5))
    a.yaxis.set_major_locator(MaxNLocator(5))

    return im

# ============================================================
# A: Representative Chignolin C-alpha structure
# ============================================================

ax[0, 0].remove()
a = fig.add_subplot(2, 3, 1, projection="3d")

start_root = ROOT / "FULLGRID_50X50_10REP/starts"

# Choose existing starting conformation nearest the
# minimum of the reference landscape.

gro = None

for i in np.argsort(reference):

    candidate = start_root / f"node_{nodes[i]:04d}.gro"

    if candidate.is_file():
        gro = candidate
        break

if gro is None:
    raise FileNotFoundError("No Chignolin GRO structure found")

ca = []

for line in gro.read_text().splitlines()[2:-1]:

    if line[10:15].strip() == "CA":

        ca.append([
            float(line[20:28]),
            float(line[28:36]),
            float(line[36:44])
        ])

ca = np.asarray(ca)

if len(ca) != 10:
    raise ValueError(
        f"Expected 10 C-alpha atoms, found {len(ca)}"
    )

ca -= ca.mean(axis=0)

for i in range(len(ca)-1):

    segment = ca[i:i+2]

    a.plot(
        segment[:, 0],
        segment[:, 1],
        segment[:, 2],
        color=plt.cm.viridis(i/(len(ca)-1)),
        linewidth=7
    )

a.scatter(
    ca[:, 0], ca[:, 1], ca[:, 2],
    c=np.arange(len(ca)),
    cmap="viridis",
    s=90,
    edgecolor="white"
)

a.set_box_aspect([1, 1, 1])
a.view_init(elev=25, azim=40)
a.set_axis_off()

a.set_title("Chignolin")
a.text2D(
    0.025, 0.97, "A",
    transform=a.transAxes,
    fontsize=26,
    fontweight="bold",
    va="top"
)

# ============================================================
# B: MBAR reference landscape
# ============================================================

a = ax[0, 1]

im = landscape(
    a, reference, "viridis",
    0, vmax,
    "MBAR reference"
)

fig.colorbar(
    im, ax=a, shrink=0.83,
    extend="max",
    label=r"$F/k_BT$"
)

label_panel(a, "B")

# ============================================================
# C: GAPS reconstruction
# ============================================================

a = ax[0, 2]

im = landscape(
    a, gp, "viridis",
    0, vmax,
    "GAPS reconstruction (R2)"
)

fig.colorbar(
    im, ax=a, shrink=0.83,
    extend="both",
    label=r"$F/k_BT$"
)

label_panel(a, "C")

# ============================================================
# D: Signed reconstruction error
# ============================================================

a = ax[1, 0]

im = landscape(
    a, error, "RdBu_r",
    -emax, emax,
    "Reconstruction error"
)

fig.colorbar(
    im, ax=a, shrink=0.83,
    extend="both",
    label=r"$(F_{\mathrm{GAPS}}-F_{\mathrm{ref}})/k_BT$"
)

label_panel(a, "D")

# ============================================================
# E: Validation convergence
# ============================================================

a = ax[1, 1]

for rep, color in zip(REPS, COLORS):

    h = histories[rep]

    a.plot(
        h[:, 2], h[:, 3],
        color=color,
        linewidth=1.8,
        alpha=0.70,
        label=f"R{rep}"
    )

# Interpolate to common MD budgets for ensemble statistics.

xmin = max(h[:, 2].min() for h in histories.values())
xmax = min(h[:, 2].max() for h in histories.values())

common_md = np.linspace(xmin, xmax, 300)

curves = np.asarray([
    np.interp(
        common_md, h[:, 2], h[:, 3]
    )
    for h in histories.values()
])

mean = curves.mean(axis=0)
sd = curves.std(axis=0, ddof=1)

a.fill_between(
    common_md,
    np.maximum(0, mean-sd),
    mean+sd,
    color="#444444",
    alpha=0.16,
    linewidth=0
)

a.plot(
    common_md, mean,
    color="#222222",
    linewidth=3,
    label="Mean"
)

a.set_xlabel("Cumulative MD (ns)")
a.set_ylabel(r"Validation RMSE ($k_BT$)")
a.set_title("Learning convergence")

a.legend(
    frameon=False,
    ncol=2
)

a.set_ylim(bottom=0)
label_panel(a, "E")

# ============================================================
# F: Accuracy versus computational cost
# ============================================================

a = ax[1, 2]

fullgrid_cost = len(nodes) * MD_PER_WINDOW

# Global RMSE of the ten previously evaluated full-grid replicas.
fullgrid_rmse = np.array([
    0.2407629544,
    0.2083696680,
    0.2378079022,
    0.2003339152,
    0.3843623927,
    0.1927629311,
    0.2425261973,
    0.2439732961,
    0.1866909879,
    0.2270251133
])

a.scatter(
    final_results[:, 2],
    final_results[:, 4],
    color="#0072B2",
    s=55,
    alpha=0.6
)

a.errorbar(
    final_results[:, 2].mean(),
    final_results[:, 4].mean(),
    xerr=final_results[:, 2].std(ddof=1),
    yerr=final_results[:, 4].std(ddof=1),
    fmt="o",
    markersize=13,
    color="#0072B2",
    capsize=6,
    linewidth=2.5,
    label="GAPS"
)

a.errorbar(
    fullgrid_cost,
    fullgrid_rmse.mean(),
    yerr=fullgrid_rmse.std(ddof=1),
    fmt="s",
    markersize=13,
    color="#D55E00",
    capsize=6,
    linewidth=2.5,
    label="Full grid"
)

a.set_xlabel("Cumulative MD (ns)")
a.set_ylabel(r"Global RMSE ($k_BT$)")
a.set_title("Accuracy and sampling cost")

a.set_xlim(25, 103)
a.set_ylim(bottom=0)

a.legend(frameon=False, loc="upper right")

savings = 100 * (
    1-final_results[:, 2].mean()/fullgrid_cost
)

a.text(
    0.50, 0.13,
    f"{savings:.1f}% less MD",
    transform=a.transAxes,
    fontsize=20,
    color="#0072B2",
    fontweight="bold",
    ha="center"
)

label_panel(a, "F")

# ============================================================
# Save outputs
# ============================================================

stem = OUT / "Chignolin_GAPS_AL100_SixPanel"

fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
fig.savefig(stem.with_suffix(".png"), dpi=450,
            bbox_inches="tight")

plt.close(fig)

with open(OUT/"Chignolin_learning_curves.csv", "w") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Replica", "AL", "Paid_windows", "MD_ns",
        "Validation_RMSE", "Global_RMSE"
    ])

    writer.writerows(records)

print("Saved:", stem.with_suffix(".pdf"))
print("Saved:", stem.with_suffix(".png"))
print("Structure used:", gro)

print("Final validation RMSE:",
      final_results[:,3].mean(),
      "+/-",final_results[:,3].std(ddof=1))

print("Final global RMSE:",
      final_results[:,4].mean(),
      "+/-",final_results[:,4].std(ddof=1))

print("Full-grid global RMSE:",
      fullgrid_rmse.mean(),
      "+/-",fullgrid_rmse.std(ddof=1))

print("MD savings:", savings)

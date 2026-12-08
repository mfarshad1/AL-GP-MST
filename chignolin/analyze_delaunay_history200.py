from pathlib import Path
from scipy.spatial import Delaunay, cKDTree

# Use the actual independent GAPS forces.
independent_src = Path(
    "analyze_single_replica_gls_history100.py"
).read_text()

exec(compile(
    independent_src.split("\nhistory = []")[0],
    "independent_setup","exec"
))

out = gaps/"DELAUNAY_GLS"
out.mkdir(exist_ok=True)

physical = set(map(int,nodes))
grid_tree = cKDTree(xy)

native_neighbors = ch.neighbors

# Reuse exactly the same Delaunay construction.
graph_src = Path("compare_uniform_gaps.py").read_text()

exec(compile(
    graph_src[
        graph_src.index("def geometric_graph("):
        graph_src.index("history = []")
    ],
    "graph_setup","exec"
))

for step in range(201):

    saved = out/f"step_{step:02d}.npz"

    if saved.exists():

        with np.load(saved) as d:
            print(
                f"AL {step:03d} | Cached | "
                f"Validation {float(d['validation_rmse']):.4f} | "
                f"Global {float(d['global_rmse']):.4f}",
                flush=True
            )

        continue

    print(f"\n===== AL STEP {step} =====",flush=True)

    with np.load(
        gaps/"analysis"/f"step_{step:02d}.npz"
    ) as d:

        paid = d["paid_nodes"].astype(int)
        anchor = int(d["anchor"])

    assert not np.intersect1d(
        paid,validation
    ).size

    if np.linalg.matrix_rank(
        xy[paid]-xy[paid].mean(axis=0)
    ) < 2:

        print("SKIPPED: collinear sampling network",
              flush=True)
        continue

    try:
        adjacency = geometric_graph(paid)
    except Exception as e:
        print("GRAPH FAILED:",repr(e),flush=True)
        continue

    ch.neighbors = lambda g:adjacency.get(
        int(g),[]
    )

    edges = [
        (g,h)
        for g in paid
        for h in adjacency[g]
        if h>g
    ]

    lengths = np.array([
        np.linalg.norm(xy[g]-xy[h])
        for g,h in edges
    ])

    print("Paid nodes:",len(paid))
    print("Edges:",len(edges))
    print("Median edge length:",np.median(lengths))
    print("Maximum edge length:",np.max(lengths))

    tf.keras.utils.set_random_seed(20261126)

    try:

        pp,energy,cov = integrate_gls(
            paid,anchor
        )

        pred,scale = fit_centered_gp(
            pp,energy,cov,True
        )

        v = np.std(
            pred[validation]-reference[validation]
        )

        gerr = np.std(
            pred[nodes]-reference[nodes]
        )

        print("Validation RMSE:",v)
        print("Global RMSE:",gerr)
        print("Covariance scale:",scale)

        np.savez_compressed(
            out/f"step_{step:02d}.npz",
            paid_nodes=pp,
            validation_nodes=validation,
            mean_kbt=pred,
            integrated_energies=energy,
            energy_covariance=cov,
            covariance_scale=scale,
            validation_rmse=v,
            global_rmse=gerr,
            anchor=anchor
        )

    except Exception as e:
        print("FAILED:",repr(e))

    finally:
        ch.neighbors = native_neighbors

# Collect all completed results.
history = []

for p in sorted(
    out.glob("step_*.npz"),
    key=lambda p:int(p.stem.split("_")[-1])
):
    step = int(p.stem.split("_")[-1])

    with np.load(p) as d:
        history.append([
            step,
            len(d["paid_nodes"]),
            float(d["validation_rmse"]),
            float(d["global_rmse"]),
            float(d["covariance_scale"])
        ])

np.savetxt(
    out/"learning_history.csv",
    history,
    delimiter=",",
    header="step,paid,validation_rmse,global_rmse,scale",
    comments=""
)

print("ANALYSIS COMPLETE")

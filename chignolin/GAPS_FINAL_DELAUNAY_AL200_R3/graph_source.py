from pathlib import Path
from scipy.spatial import Delaunay, cKDTree

# Reuse the existing full-grid single-replica force reader
# and GLS covariance-scaled GP.
comparison_source = Path(
    "analyze_fullgrid_1rep_gls.py"
).read_text()

exec(compile(
    comparison_source.split(
        'with np.load(new/"GLS_SCALED_GP/step_100.npz")'
    )[0],
    "uniform_comparison_setup","exec"
))

out = root/"UNIFORM_GAPS_COMPARISON"
out.mkdir(exist_ok=True)

validation = np.load(
    new/"validation_nodes.npy"
).astype(int)

allowed = np.load(
    new/"training_allowed_nodes.npy"
).astype(int)

physical = set(map(int,nodes))

reference = np.full(len(xy),np.nan)
reference[nodes] = np.asarray(ref).ravel()

assert np.isfinite(reference[validation]).all()
assert not np.intersect1d(allowed,validation).size

native_neighbors = ch.neighbors

grid_tree = cKDTree(xy)


def uniform_nodes(n,anchor):

    # Deterministic space-filling selection.
    # No forces, GP predictions or reference energies used.

    selected = [int(anchor)]

    d2 = np.sum(
        (xy[allowed]-xy[anchor])**2,
        axis=1
    )

    while len(selected)<n:

        g = int(allowed[np.argmax(d2)])

        selected.append(g)

        new_d2 = np.sum(
            (xy[allowed]-xy[g])**2,
            axis=1
        )

        d2 = np.minimum(d2,new_d2)

    assert len(set(selected))==n

    return np.array(sorted(selected))


def geometric_graph(paid):

    paid = np.array(sorted(paid),dtype=int)

    tri = Delaunay(xy[paid])

    edges = set()

    for simplex in tri.simplices:

        for i,j in [(0,1),(0,2),(1,2)]:

            g = int(paid[simplex[i]])
            h = int(paid[simplex[j]])

            edges.add(tuple(sorted((g,h))))

    adjacency = {
        int(g):[] for g in paid
    }

    for g,h in sorted(edges):

        # Reject edges crossing unsupported regions.
        points = np.linspace(
            xy[g],xy[h],30
        )

        _,nearest = grid_tree.query(points)

        if not all(
            int(k) in physical for k in nearest
        ):
            continue

        adjacency[g].append(h)
        adjacency[h].append(g)

    return adjacency


history = []

for step in [50,100]:

    with np.load(
        new/"analysis"/f"step_{step:02d}.npz"
    ) as d:

        gaps_paid = d["paid_nodes"].astype(int)
        anchor = int(d["anchor"])

    n = len(gaps_paid)

    uniform_paid = uniform_nodes(n,anchor)

    cases = [
        ("GAPS_native",gaps_paid,False),
        ("GAPS_Delaunay",gaps_paid,True),
        ("Uniform_Delaunay",uniform_paid,True)
    ]

    for name,paid,use_delaunay in cases:

        assert not np.intersect1d(
            paid,validation
        ).size

        if use_delaunay:

            adjacency = geometric_graph(paid)

            ch.neighbors = lambda g:adjacency.get(
                int(g),[]
            )

        else:

            ch.neighbors = native_neighbors

        print(
            f"\n===== AL{step} {name} =====",
            flush=True
        )

        tf.keras.utils.set_random_seed(
            20261126
        )

        try:

            pp,energy,cov = integrate_gls(
                paid,anchor
            )

            pred,scale = fit_centered_gp(
                pp,energy,cov,True
            )

            v = np.std(
                pred[validation]
                -reference[validation]
            )

            gerr = np.std(
                pred[nodes]-reference[nodes]
            )

            print("Paid nodes:",len(pp))
            print("MD time (ns):",len(pp)*0.05)
            print("Validation RMSE:",v)
            print("Global RMSE:",gerr)
            print("Covariance scale:",scale)

            history.append([
                step,name,len(pp),v,gerr,scale
            ])

            np.savez_compressed(
                out/f"{name}_AL{step}.npz",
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

            print("FAILED:",repr(e),flush=True)

        finally:

            ch.neighbors = native_neighbors


print("\n===== FINAL COMPARISON =====")

print(
    f"{'AL':>4s} {'Method':22s} {'Paid':>6s} "
    f"{'Validation':>12s} {'Global':>10s}"
)

for step,name,n,v,g,s in history:

    print(
        f"{step:4d} {name:22s} {n:6d} "
        f"{v:12.4f} {g:10.4f}"
    )

print("ANALYSIS COMPLETE")

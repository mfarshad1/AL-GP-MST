from pathlib import Path
import numpy as np
from scipy.linalg import (
    helmert, cho_factor, cho_solve, cholesky
)

# Preserve the original GP setup and force reader.
source = Path("analyze_correlated_energy_gp.py")
text = source.read_text()
exec(compile(
    text.split("\nhistory = []")[0],
    str(source), "exec"
))

out = root/"GAPS_GLS_ENERGY_GP"
out.mkdir(exist_ok=True)

def integrate_gls(paid, anchor):

    paid = np.asarray(sorted(map(int, paid)))
    n = len(paid)
    S = set(paid)
    index = {g:i for i,g in enumerate(paid)}

    ch.ensure_connected(S)

    F = np.array([read_force(g)[0] for g in paid])
    C = np.array([read_force(g)[1] for g in paid])

    edges = [
        (g,h)
        for g in paid
        for h in ch.neighbors(g)
        if h in S and h > g
    ]

    m = len(edges)

    A = np.zeros((m,n))
    B = np.zeros((m,2*n))

    for e,(g,h) in enumerate(edges):

        i,j = index[g],index[h]
        dr = xy[h]-xy[g]

        A[e,i] = -1
        A[e,j] = 1

        B[e,2*i:2*i+2] = 0.5*dr
        B[e,2*j:2*j+2] = 0.5*dr

    work = B@F.ravel()

    # Correlated edge covariance.
    L = np.array([
        cholesky(c+1e-10*np.eye(2),lower=True)
        for c in C
    ])

    BL = np.einsum(
        "epi,pij->epj",
        B.reshape(m,n,2),L
    ).reshape(m,2*n)

    edge_cov = BL@BL.T

    # Reference-independent energy representation.
    H = helmert(n,full=False)
    D = A@H.T

    # Estimate additional edge discrepancy from
    # the ordinary least-squares loop residual.
    Q,_ = np.linalg.qr(D,mode="reduced")
    residual = work-Q@(Q.T@work)

    expected = (
        np.trace(edge_cov)
        -np.sum(Q*(edge_cov@Q))
    )

    dof = m-n+1

    typical_sd = np.sqrt(
        np.median(np.diag(edge_cov))
    )

    floor = max(0.05*typical_sd,1e-6)

    tau2 = max(
        (residual@residual-expected)/max(dof,1),
        floor**2
    )

    V = edge_cov+tau2*np.eye(m)

    solver = cho_factor(V)

    WD = cho_solve(solver,D)
    Wwork = cho_solve(solver,work)

    normal = D.T@WD
    normal_solver = cho_factor(normal)

    energy_c = cho_solve(
        normal_solver,D.T@Wwork
    )

    cov_c = cho_solve(
        normal_solver,np.eye(n-1)
    )

    energy = H.T@energy_c
    covariance = H.T@cov_c@H

    print("Edges:",m,flush=True)
    print("Independent cycles:",dof,flush=True)
    print("Additional edge SD:",np.sqrt(tau2),flush=True)

    print("GLS residual:",np.std(
        A@energy-work
    ),flush=True)

    return paid,energy,covariance


def fit_centered_gp(paid,energy,covariance,
                    learn_scale=False):

    energy = energy-energy.mean()

    labels = dict(zip(paid,energy))

    model,Xs,ns,y,ym,ys = ch.simple_fit(
        gpc,xy,labels,set(paid),800
    )

    assert np.array_equal(ns,paid)

    dtype = gpflow.default_float()

    X = tf.convert_to_tensor(Xs[ns],dtype=dtype)
    Xall = tf.convert_to_tensor(Xs,dtype=dtype)

    n = len(paid)

    H = tf.convert_to_tensor(
        helmert(n,full=False),dtype=dtype
    )

    Y = tf.convert_to_tensor(
        energy[:,None]/float(ys),dtype=dtype
    )

    Y = H@Y

    C = tf.convert_to_tensor(
        covariance/float(ys)**2,dtype=dtype
    )

    C = H@C@tf.transpose(H)

    I = tf.eye(n-1,dtype=dtype)

    scale = gpflow.Parameter(
        1.0,transform=gpflow.utilities.positive()
    )

    def matrix():

        K = H@model.kernel(X)@tf.transpose(H)

        return (
            K
            +scale**2*C
            +(model.likelihood.variance+1e-6)*I
        )

    def loss():

        L = tf.linalg.cholesky(matrix())
        alpha = tf.linalg.cholesky_solve(L,Y)

        return (
            0.5*tf.reduce_sum(Y*alpha)
            +tf.reduce_sum(
                tf.math.log(tf.linalg.diag_part(L))
            )
        )

    variables = list(model.kernel.trainable_variables)
    variables += list(model.likelihood.trainable_variables)

    if learn_scale:
        variables += list(scale.trainable_variables)

    result = gpflow.optimizers.Scipy().minimize(
        loss,variables,
        options={"maxiter":300}
    )

    L = tf.linalg.cholesky(matrix())
    alpha = tf.linalg.cholesky_solve(L,Y)

    cross = model.kernel(Xall,X)@tf.transpose(H)

    pred = np.asarray(cross@alpha).ravel()*float(ys)

    # Align to the original reference node.
    pred -= pred[anchor]

    print("Covariance scale:",float(scale.numpy()))
    print("GP noise variance:",float(
        model.likelihood.variance.numpy()
    ))
    print("Optimizer success:",result.success)

    return pred,float(scale.numpy())


with np.load(gaps/"analysis/step_50.npz") as d:
    paid = d["paid_nodes"].astype(int)
    anchor = int(d["anchor"])
    original = d["mean_kbt"].ravel()

with np.load(
    root/"GAPS_CORRELATED_ENERGY_GP/step_50.npz"
) as d:
    previous = d["correlated_gp"].ravel()

paid,energy,cov = integrate_with_covariance(
    paid,anchor
)

print("\n===== CENTERED GP =====",flush=True)

pred1,s1 = fit_centered_gp(
    paid,energy,cov,False
)

print("\n===== CENTERED GP + LEARNED SCALE =====",
      flush=True)

pred2,s2 = fit_centered_gp(
    paid,energy,cov,True
)

print("\n===== GLS INTEGRATION =====",flush=True)

paid_gls,energy_gls,cov_gls = integrate_gls(
    paid,anchor
)

print("\n===== GLS + CENTERED GP =====",flush=True)

pred3,s3 = fit_centered_gp(
    paid_gls,energy_gls,cov_gls,False
)

print("\n===== GLS + CENTERED GP + LEARNED SCALE =====",
      flush=True)

pred4,s4 = fit_centered_gp(
    paid_gls,energy_gls,cov_gls,True
)

print("\n===== FINAL COMPARISON =====")

methods = {
    "Original GAPS":original,
    "Previous covariance GP":previous,
    "Centered covariance GP":pred1,
    "Centered GP + learned scale":pred2,
    "GLS + centered GP":pred3,
    "GLS + centered GP + learned scale":pred4
}

with np.load(
    root/"FULLGRID_CORRELATED_ENERGY_GP"
        /"fullgrid_covariance_reference.npz"
) as d:
    full = d["covariance_gp"].ravel()

print(f"{'Method':40s} {'MBAR RMSE':>12s} {'Grid RMSE':>12s}")

for name,pred in methods.items():

    print(
        f"{name:40s} "
        f"{np.std(pred[nodes]-ref):12.4f} "
        f"{np.std(pred[nodes]-full[nodes]):12.4f}"
    )

np.savez_compressed(
    out/"step_50.npz",
    paid_nodes=paid,
    anchor=anchor,
    original_gp=original,
    previous_covariance_gp=previous,
    centered_gp=pred1,
    centered_scaled_gp=pred2,
    gls_gp=pred3,
    gls_scaled_gp=pred4,
    gls_energies=energy_gls,
    gls_covariance=cov_gls,
    covariance_scales=[s1,s2,s3,s4]
)

print("\nANALYSIS COMPLETE:",out)

from pathlib import Path
from types import SimpleNamespace
import json
import ast

import numpy as np

from scipy.spatial import Delaunay, cKDTree
from scipy.linalg import (
    helmert, cho_factor, cho_solve, cholesky
)

import chignolin_gaps_array as ch

root = Path.cwd()
xy = np.load(root/"grid_points.npy")

physical = set(np.loadtxt(
    root/"supported_nodes.txt",dtype=int
))

grid_tree = cKDTree(xy)

native_neighbors = ch.neighbors
native_integrate = ch.integrate
native_setup_ml = ch.setup_ml

KBT = ch.KBT
cache = {}
state = {}


# Import only the required functions.
# Do not execute the retrospective analysis scripts.
def load_function(filename,name):

    tree = ast.parse(Path(filename).read_text())

    function = next(
        n for n in tree.body
        if isinstance(n,ast.FunctionDef)
        and n.name == name
    )

    module = ast.Module(
        body=[function],type_ignores=[]
    )

    exec(
        compile(module,filename,"exec"),
        globals()
    )


load_function("gls_source.py","integrate_gls")
load_function("graph_source.py","geometric_graph")


def read_force(g):

    if g not in cache:

        w = root/"windows"/f"node_{g:04d}"

        d = json.loads(
            (w/"force.json").read_text()
        )

        c = json.loads(
            (w/"force_covariance.json").read_text()
        )

        F = np.asarray(
            d["gradient_center_kj_mol_nm"]
        )/KBT

        C = np.asarray(
            c["gradient_covariance"]
        )/KBT**2

        assert np.isfinite(F).all()
        assert np.isfinite(C).all()
        assert C.shape == (2,2)

        cache[g] = F,C

    return cache[g]


def online_integrate(points,paid,gradients,anchor):

    pp = np.asarray(sorted(paid),dtype=int)

    assert not set(pp).intersection(ch.VALIDATION)

    # Retain the original path information.
    _,parents,_ = native_integrate(
        points,paid,gradients,anchor
    )

    adjacency = None

    if np.linalg.matrix_rank(
        xy[pp]-xy[pp].mean(axis=0)
    ) >= 2:

        adjacency = geometric_graph(pp)

        # Check graph connectivity.
        visited = {int(pp[0])}
        pending = list(visited)

        while pending:
            g = pending.pop()

            for h in adjacency[g]:
                if h not in visited:
                    visited.add(h)
                    pending.append(h)

        if len(visited) != len(pp):
            adjacency = None

    if adjacency is None:
        print("ONLINE GRAPH: native GLS",flush=True)
    else:
        print("ONLINE GRAPH: Delaunay GLS",flush=True)

    try:

        if adjacency is not None:
            ch.neighbors = lambda g: adjacency[int(g)]

        pp,energy,cov = integrate_gls(
            pp,anchor
        )

        energy -= energy[np.where(pp==anchor)[0][0]]

        index = {
            int(g):i for i,g in enumerate(pp)
        }

        residuals = []

        for g in pp:
            for h in ch.neighbors(g):

                if h in index and h > g:

                    work = (
                        0.5*(gradients[g]+gradients[h])
                        @(points[h]-points[g])
                    )

                    residuals.append(
                        energy[index[h]]
                        -energy[index[g]]
                        -work
                    )

    finally:
        # Restore original path-paying graph.
        ch.neighbors = native_neighbors

    state["paid"] = pp
    state["covariance"] = cov
    state["energy"] = energy
    state["anchor"] = anchor

    return (
        dict(zip(pp,energy)),
        parents,
        float(np.std(residuals))
    )


def setup_online_ml():

    gpc = native_setup_ml()

    tf,gpflow = gpc[:2]

    original_builder = gpc[2]

    def build_once(X,z,kernel_mode,spec,ard,iters,
                   m_prev=None,jitter=1e-6):

        from scipy.linalg import solve_triangular

        pp = state["paid"]
        energy = state["energy"]

        ym,ys = gpc[6](energy)

        assert len(X) == len(pp)

        assert np.allclose(
            z,(energy-ym)/ys
        )

        model = original_builder(
            X,z,kernel_mode,spec,ard,iters,
            m_prev=None
        )

        dtype = gpflow.default_float()

        Xt = tf.convert_to_tensor(X,dtype=dtype)

        H = tf.convert_to_tensor(
            helmert(len(pp),full=False),
            dtype=dtype
        )

        Y = H@tf.convert_to_tensor(
            energy[:,None]/ys,dtype=dtype
        )

        C = tf.convert_to_tensor(
            state["covariance"]/ys**2,
            dtype=dtype
        )

        C = H@C@tf.transpose(H)

        I = tf.eye(len(pp)-1,dtype=dtype)

        scale = gpflow.Parameter(
            1.0,transform=gpflow.utilities.positive()
        )

        def matrix():

            K = H@model.kernel(Xt)@tf.transpose(H)

            return (
                K+scale**2*C
                +(model.likelihood.variance+jitter)*I
            )

        def loss():

            L = tf.linalg.cholesky(matrix())
            a = tf.linalg.cholesky_solve(L,Y)

            return (
                0.5*tf.reduce_sum(Y*a)
                +tf.reduce_sum(
                    tf.math.log(tf.linalg.diag_part(L))
                )
            )

        variables = (
            list(model.kernel.trainable_variables)
            +list(model.likelihood.trainable_variables)
            +list(scale.trainable_variables)
        )

        result = gpflow.optimizers.Scipy().minimize(
            loss,variables,
            options={"maxiter":300}
        )

        print("ONLINE covariance scale:",
              float(scale.numpy()),flush=True)

        print("ONLINE optimizer success:",
              result.success,flush=True)

        if not result.success:
            raise RuntimeError(str(result.message))

        L = tf.linalg.cholesky(matrix())
        alpha = tf.linalg.cholesky_solve(L,Y)

        aidx = np.where(
            pp==state["anchor"]
        )[0][0]

        Xa = Xt[aidx:aidx+1]

        def posterior(Xnew):

            Xnew = tf.convert_to_tensor(
                Xnew,dtype=dtype
            )

            cross = (
                model.kernel(Xnew,Xt)
                @tf.transpose(H)
            )

            cross_anchor = (
                model.kernel(Xa,Xt)
                @tf.transpose(H)
            )

            # Posterior of F(x)-F(anchor).
            cross = cross-cross_anchor

            mu = np.asarray(
                cross@alpha
            ).ravel()-ym/ys

            V = solve_triangular(
                L.numpy(),
                cross.numpy().T,
                lower=True
            )

            prior_var = (
                model.kernel(Xnew,full_cov=False)
                +model.kernel(Xa,full_cov=False)[0]
                -2*tf.reshape(
                    model.kernel(Xnew,Xa),[-1]
                )
            )

            var = np.asarray(prior_var)-np.sum(
                V**2,axis=0
            )

            same = np.all(
                np.isclose(Xnew.numpy(),Xa.numpy()),
                axis=1
            )

            mu[same] = -ym/ys
            var[same] = 0

            if not np.isfinite(mu).all():
                raise FloatingPointError(
                    "Nonfinite posterior mean"
                )

            if not np.isfinite(var).all():
                raise FloatingPointError(
                    "Nonfinite posterior variance"
                )

            if np.min(var) < -1e-7:
                raise FloatingPointError(
                    "Negative posterior variance"
                )

            return mu,np.sqrt(
                np.maximum(var,1e-12)
            )

        return SimpleNamespace(
            likelihood=model.likelihood,
            posterior=posterior,
            covariance_scale=float(scale.numpy())
        )

    def build(X,z,kernel_mode,spec,ard,iters,
              m_prev=None):

        last_error = None

        for jitter in [1e-6,1e-5,1e-4,1e-3,1e-2]:

            try:
                print(
                    "ONLINE jitter:",jitter,
                    flush=True
                )

                return build_once(
                    X,z,kernel_mode,spec,ard,iters,
                    m_prev=m_prev,jitter=jitter
                )

            except Exception as e:

                last_error = e

                print(
                    "ONLINE GP RETRY:",
                    jitter,repr(e),
                    flush=True
                )

        raise RuntimeError(
            "All GP retries failed: "+str(last_error)
        )

    def predict(model,Xnew):
        return model.posterior(Xnew)

    return (
        gpc[0],gpc[1],build,predict,
        *gpc[4:]
    )


def install():

    ch.integrate = online_integrate
    ch.setup_ml = setup_online_ml

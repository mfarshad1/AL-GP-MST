"""Original alanine GAPS v18/v17 GP engine, with 2D CV kernel dimension adaptation.
All original listed function bodies retained verbatim EXCEPT kernel_from_spec ARD lengths,
which use two Cartesian PCA coordinates instead of alanine's four periodic features.
Copyright/credit remains with original source authors.
"""
import numpy as np
from scipy.spatial import cKDTree
import tensorflow as tf
import gpflow
from gpflow import utilities as gpf_util
ALANINE_MODE = False
JITTER_DEF=5e-4
LIK_NOISE0=5e-3
LIK_NOISE_RETRY=5e-2
WHITE_NUGGET=5e-4


def standardize_fit(X):
    mu = X.mean(0)
    sd = X.std(0) + 1e-12
    return mu, sd

def standardize_apply(X, mu, sd):
    return (X - mu) / (sd + 1e-12)

def y_fit(y):
    m = float(np.mean(y))
    s = float(np.std(y) + 1e-12)
    return m, s

def y2z(y, m, s): return (np.asarray(y, float) - m) / s

def z2y(z, m, s): return np.asarray(z, float) * s + m

def unique_rows_idx(X):
    _, idx = np.unique(np.round(X, 14), axis=0, return_index=True)
    return np.sort(idx)

def rmse(y, yp):
    y = np.ravel(y); yp = np.ravel(yp)
    m = np.isfinite(y) & np.isfinite(yp)
    return float("nan") if (not np.any(m)) else float(np.sqrt(np.mean((y[m]-yp[m])**2)))

def kernel_from_spec(spec, ard, X=None, y=None):
    spec = spec.replace(" ", "").lower()

    def atom(tok):
        t = tok.lower()
        if t in ("m32","matern32"):
            return gpflow.kernels.Matern32(lengthscales=([1.0]*X.shape[1] if X is not None else [1.0,1.0]) if ard else 1.0)
        if t in ("m52","matern52"):
            return gpflow.kernels.Matern52(lengthscales=([1.0]*X.shape[1] if X is not None else [1.0,1.0]) if ard else 1.0)
        if t in ("se","rbf"):
            return gpflow.kernels.SquaredExponential(lengthscales=([1.0]*X.shape[1] if X is not None else [1.0,1.0]) if ard else 1.0)
        if t in ("rq","ratquad"):
            return gpflow.kernels.RationalQuadratic(lengthscales=([1.0]*X.shape[1] if X is not None else [1.0,1.0]) if ard else 1.0, alpha=1.0)
        if t in ("lin","linear"):
            return gpflow.kernels.Linear()
        return gpflow.kernels.Matern52(lengthscales=([1.0]*X.shape[1] if X is not None else [1.0,1.0]) if ard else 1.0)

    if "+" in spec:
        terms = spec.split("+")
        Ks = []
        for term in terms:
            if "*" in term:
                factors = term.split("*")
                k = atom(factors[0])
                for f in factors[1:]:
                    k = k * atom(f)
                Ks.append(k)
            else:
                Ks.append(atom(term))
        K = Ks[0]
        for k2 in Ks[1:]:
            K = K + k2
    elif "*" in spec:
        toks = spec.split("*")
        K = atom(toks[0])
        for t2 in toks[1:]:
            K = K * atom(t2)
    else:
        K = atom(spec)

    if X is not None and y is not None and len(y) > 2:
        var0 = max(float(np.var(y)), 1e-6)

        def init_one(k):
            if hasattr(k, "variance"):
                try: k.variance.assign(var0)
                except Exception: pass
            if hasattr(k, "lengthscales"):
                ls0 = np.clip(np.std(X, axis=0), 0.15, 3.0)
                try: k.lengthscales.assign(ls0 if ard else float(np.mean(ls0)))
                except Exception: pass
            if hasattr(k, "alpha"):
                try: k.alpha.assign(1.0)
                except Exception: pass

        stack = [K]
        while stack:
            kk = stack.pop()
            if hasattr(kk, "kernels"):
                stack.extend(list(kk.kernels))
            else:
                init_one(kk)
    return K

def psd_rescue(model):
    comps = model.kernel.kernels if hasattr(model.kernel, "kernels") else [model.kernel]
    for k in comps:
        if hasattr(k, "lengthscales"):
            ls = np.asarray(k.lengthscales.numpy(), float)
            ls = np.clip(ls, 0.25, 8.0)
            k.lengthscales.assign(ls if ls.ndim else float(ls))
        if hasattr(k, "variance"):
            k.variance.assign(max(float(k.variance.numpy()), 1e-6))
        if hasattr(k, "alpha"):
            k.alpha.assign(np.clip(float(k.alpha.numpy()), 0.2, 5.0))
    model.likelihood.variance.assign(max(float(model.likelihood.variance.numpy()), 1e-2))

def _try_minimize(m, iters):
    gpflow.optimizers.Scipy().minimize(
        m.training_loss, m.trainable_variables,
        options={"maxiter": int(iters), "disp": False}
    )

def warm_start_params(m_new, m_prev):
    if m_prev is None:
        return
    try:
        pd_prev = gpf_util.parameter_dict(m_prev)
        pd_new  = gpf_util.parameter_dict(m_new)
    except Exception:
        return
    for name, v_new in pd_new.items():
        v_old = pd_prev.get(name, None)
        if v_old is None:
            continue
        try:
            if v_new.shape == v_old.shape:
                v_new.assign(v_old)
        except Exception:
            pass

def build_gpr(X, z, kernel_mode, spec, ard, iters, m_prev=None):
    X = np.asarray(X, float)
    z = np.asarray(z, float).reshape(-1)
    if X.shape[0] < 2:
        raise RuntimeError("Not enough training points.")

    retry_jitters = [JITTER_DEF, 5e-4, 2e-3, 1e-2]
    retry_noises  = [LIK_NOISE0, LIK_NOISE_RETRY, 5e-2, 1e-1]
    last_err = None

    for jj, nv in zip(retry_jitters, retry_noises):
        try:
            gpflow.config.set_default_jitter(float(jj))
            Xtf = tf.convert_to_tensor(X, tf.float64)
            ztf = tf.convert_to_tensor(z.reshape(-1, 1), tf.float64)

            if str(kernel_mode).lower() == "structured":
                base = structured_kernel_1d3d(ard=ard)
            else:
                base = kernel_from_spec(spec, ard, X, z)

            white = gpflow.kernels.White(variance=WHITE_NUGGET)
            gpflow.set_trainable(white.variance, False)
            K = base + white

            m = gpflow.models.GPR((Xtf, ztf), kernel=K,
                                  mean_function=gpflow.mean_functions.Zero())
            warm_start_params(m, m_prev)
            m.likelihood.variance.assign(float(nv))
            psd_rescue(m)

            try:
                _try_minimize(m, iters)
            except Exception:
                psd_rescue(m)
                _try_minimize(m, max(200, iters // 2))

            psd_rescue(m)
            mu, var = m.predict_f(Xtf)
            mu = mu.numpy(); var = var.numpy()
            if (not np.all(np.isfinite(mu))) or (not np.all(np.isfinite(var))) or np.any(var <= 0):
                raise FloatingPointError("predict_f produced non-finite/invalid variance.")
            return m
        except Exception as e:
            last_err = e

    raise RuntimeError(f"GP build failed after retries. Last error: {last_err}")

def predict_mu_std_z(m, Xnew):
    Xtf = tf.convert_to_tensor(np.asarray(Xnew, float), tf.float64)
    try:
        mu, var = m.predict_f(Xtf)
    except Exception:
        psd_rescue(m)
        mu, var = m.predict_f(Xtf)
    mu = mu.numpy().ravel()
    var = np.nan_to_num(var.numpy().ravel(), nan=1e-6, posinf=1e6, neginf=1e-12)
    std = np.sqrt(np.maximum(var, 1e-12))
    return mu, std

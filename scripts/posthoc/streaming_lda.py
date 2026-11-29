"""Streaming equivalent of sklearn LinearDiscriminantAnalysis(solver="lsqr",
shrinkage="auto", priors=...) for data too large to hold in memory.

Reproduces sklearn 1.5.2 maths from sufficient statistics:
  covariance_ = sum_k prior_k * _cov(X_k, "auto"), where _cov standardises X_k
  (StandardScaler, ddof 0, zero variance -> scale 1), applies ledoit_wolf, and
  rescales; ledoit_wolf_shrinkage is computed from Z^T Z and (Z^2)^T (Z^2).
  coef_ = lstsq(covariance_, means_.T)^T ; intercept_ = -0.5 diag(means coef^T) + log priors
  binary: coef_[1]-coef_[0], intercept_[1]-intercept_[0].
Verified against sklearn on a subsample (see t3_lda_baseline.py --verify-lda).
"""
from __future__ import annotations

import numpy as np
from scipy import linalg


def _batches(dataset, idx, transform, batch=2048):
    for s in range(0, len(idx), batch):
        b = idx[s:s + batch]
        F, keep = transform(dataset[b])
        yield b[keep], np.asarray(F[keep], dtype=np.float64)


def fit(dataset, idx, y, transform, priors=(0.5, 0.5)):
    idx = np.asarray(idx)
    classes = (0, 1)
    n = {k: 0 for k in classes}
    s1, s2 = {}, {}
    for b, F in _batches(dataset, idx, transform):
        for k in classes:
            Fk = F[y[b] == k]
            if not len(Fk):
                continue
            if k not in s1:
                s1[k] = np.zeros(F.shape[1])
                s2[k] = np.zeros(F.shape[1])
            n[k] += len(Fk)
            s1[k] += Fk.sum(0)
            s2[k] += (Fk ** 2).sum(0)
    means = {k: s1[k] / n[k] for k in classes}
    scale = {}
    for k in classes:
        var = np.maximum(s2[k] / n[k] - means[k] ** 2, 0.0)
        sc = np.sqrt(var)
        sc[var < 10 * np.finfo(np.float64).eps] = 1.0  # sklearn _handle_zeros_in_scale
        scale[k] = sc
    p = len(means[0])
    A = {k: np.zeros((p, p)) for k in classes}
    B = {k: np.zeros((p, p)) for k in classes}
    zsum = {k: np.zeros(p) for k in classes}
    for b, F in _batches(dataset, idx, transform):
        for k in classes:
            Fk = F[y[b] == k]
            if not len(Fk):
                continue
            Z = (Fk - means[k]) / scale[k]
            zsum[k] += Z.sum(0)
            A[k] += Z.T @ Z
            Z2 = Z * Z
            B[k] += Z2.T @ Z2
    cov = np.zeros((p, p))
    shrinkages = {}
    for k in classes:
        nk = n[k]
        zbar = zsum[k] / nk  # ledoit_wolf re-centres (tiny numerically)
        Ak = A[k] - nk * np.outer(zbar, zbar)
        emp = Ak / nk
        trace = np.diag(emp).copy()
        mu = trace.sum() / p
        # beta_ uses squared centred values; re-centring correction is O(zbar^2) ~ 1e-30
        beta_ = B[k].sum()
        delta_ = (Ak ** 2).sum() / nk ** 2
        beta = 1.0 / (p * nk) * (beta_ / nk - delta_)
        delta = (delta_ - 2.0 * mu * trace.sum() + p * mu ** 2) / p
        beta = min(beta, delta)
        sh = 0.0 if beta == 0 else beta / delta
        shrinkages[k] = float(sh)
        shrunk = (1.0 - sh) * emp
        shrunk.flat[:: p + 1] += sh * mu
        cov += priors[k] * (scale[k][:, None] * shrunk * scale[k][None, :])
    M = np.vstack([means[0], means[1]])
    coef = linalg.lstsq(cov, M.T)[0].T
    intercept = -0.5 * np.diag(M @ coef.T) + np.log(np.asarray(priors))
    return {"coef": coef[1] - coef[0], "intercept": float(intercept[1] - intercept[0]),
            "n_per_class": {str(k): int(n[k]) for k in classes},
            "shrinkage_per_class": {str(k): v for k, v in shrinkages.items()},
            "n_features": int(p)}


def decision_function(model, F):
    return np.asarray(F, dtype=np.float64) @ model["coef"] + model["intercept"]

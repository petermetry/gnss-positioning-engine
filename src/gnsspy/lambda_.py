"""LAMBDA integer least-squares ambiguity resolution (Teunissen 1995; de Jonge & Tiberius 1996).

Given float ambiguities a (n,) with covariance Q, find the integer vectors z minimising
(a - z)^T Q^-1 (a - z). Steps:

1. LtDL factorisation  Q = L^T D L
2. Decorrelation: integer Gauss transformations and permutations (Z-transform) that make the
   transformed covariance as diagonal as possible, which shrinks the search space dramatically
3. Sequential conditional search with a shrinking ellipsoid for the best two candidates
4. Back-transformation; the ratio of the second-best to best squared norm is used for validation
"""
from __future__ import annotations

import numpy as np


def ldl(Q: np.ndarray):
    n = len(Q)
    A = Q.copy()
    L = np.zeros((n, n))
    D = np.zeros(n)
    for i in range(n - 1, -1, -1):
        D[i] = A[i, i]
        if D[i] <= 0:
            raise np.linalg.LinAlgError("covariance not positive definite")
        L[i, :i + 1] = A[i, :i + 1] / np.sqrt(D[i])
        for j in range(i):
            A[j, :j + 1] -= L[i, :j + 1] * L[i, j]
        L[i, :i + 1] /= L[i, i]
    return L, D


def _gauss(L, Z, i, j):
    mu = round(L[i, j])
    if mu != 0:
        L[i:, j] -= mu * L[i:, i]
        Z[:, j] -= mu * Z[:, i]


def _perm(L, D, j, delta, Z):
    eta = D[j] / delta
    lam = D[j + 1] * L[j + 1, j] / delta
    D[j] = eta * D[j + 1]
    D[j + 1] = delta
    for k in range(j):
        a0, a1 = L[j, k], L[j + 1, k]
        L[j, k] = -L[j + 1, j] * a0 + a1
        L[j + 1, k] = eta * a0 + lam * a1
    L[j + 1, j] = lam
    L[j + 2:, [j, j + 1]] = L[j + 2:, [j + 1, j]]
    Z[:, [j, j + 1]] = Z[:, [j + 1, j]]


def reduction(L, D):
    n = len(D)
    Z = np.eye(n)
    j, k = n - 2, n - 2
    while j >= 0:
        if j <= k:
            for i in range(j + 1, n):
                _gauss(L, Z, i, j)
        delta = D[j] + L[j + 1, j] ** 2 * D[j + 1]
        if delta + 1e-6 < D[j + 1]:
            _perm(L, D, j, delta, Z)
            k = j
            j = n - 2
        else:
            j -= 1
    return L, D, Z


def search(L, D, zs, m: int = 2):
    """Best m integer candidates by sequential conditional search (shrinking ellipsoid)."""
    n = len(D)
    maxdist = 1e99
    S = np.zeros((n, n))
    dist = np.zeros(n)
    zb = np.zeros(n)
    z = np.zeros(n)
    step = np.zeros(n)
    k = n - 1
    zb[k] = zs[k]
    z[k] = round(zb[k])
    y = zb[k] - z[k]
    step[k] = np.sign(y) if y != 0 else 1.0
    cands, norms = [], []
    for _ in range(100000):
        newdist = dist[k] + y * y / D[k]
        if newdist < maxdist:
            if k != 0:
                k -= 1
                dist[k] = newdist
                S[k, :k + 1] = S[k + 1, :k + 1] + (z[k + 1] - zb[k + 1]) * L[k + 1, :k + 1]
                zb[k] = zs[k] + S[k, k]
                z[k] = round(zb[k])
                y = zb[k] - z[k]
                step[k] = np.sign(y) if y != 0 else 1.0
            else:
                if len(cands) < m:
                    cands.append(z.copy())
                    norms.append(newdist)
                    if len(cands) == m:
                        imax = int(np.argmax(norms))
                        maxdist = norms[imax]
                else:
                    imax = int(np.argmax(norms))
                    if newdist < norms[imax]:
                        cands[imax] = z.copy()
                        norms[imax] = newdist
                        imax = int(np.argmax(norms))
                        maxdist = norms[imax]
                z[0] += step[0]
                y = zb[0] - z[0]
                step[0] = -step[0] - np.sign(step[0])
        else:
            if k == n - 1:
                break
            k += 1
            z[k] += step[k]
            y = zb[k] - z[k]
            step[k] = -step[k] - np.sign(step[k])
    order = np.argsort(norms)
    return np.array(cands)[order], np.array(norms)[order]


def lambda_fix(a: np.ndarray, Q: np.ndarray, m: int = 2):
    """Return (best integer vector, [norm1, norm2]) for float ambiguities a with covariance Q."""
    L, D = ldl(Q)
    L, D, Z = reduction(L, D)
    zs = Z.T @ a
    E, s = search(L, D, zs, m)
    F = np.linalg.solve(Z.T, E.T).T
    return np.round(F).astype(int), s

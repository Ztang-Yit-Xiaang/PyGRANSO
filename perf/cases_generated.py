"""Sparse QP generators: problem classes in the style of the OSQP benchmark suite
(written from memory of the paper, not checked against it), plus blocks and banded.

Each returns (P upper triangle CSC, q, A CSC, l, u) with scipy matrices.
"""
import numpy as np
import scipy.sparse as sp

INF = 1e30


def _randn(rng, m, n, density):
    return sp.random(m, n, density=density, random_state=rng, data_rvs=rng.standard_normal, format="csc")


def portfolio(k, seed=1):
    """k factors, n = 100 k assets: min x'Dx + y'y - mu'x/gamma, y = F'x, 1'x = 1, x >= 0."""
    rng = np.random.default_rng(seed)
    n = 100 * k
    F = _randn(rng, n, k, 0.5)
    D = sp.diags(rng.random(n) * np.sqrt(k))
    mu = rng.standard_normal(n)
    P = sp.block_diag((2 * D, 2 * sp.eye(k)), format="csc")
    q = np.concatenate((-mu, np.zeros(k)))
    A = sp.bmat([[F.T, -sp.eye(k)], [np.ones((1, n)), None], [sp.eye(n), None]], format="csc")
    l = np.concatenate((np.zeros(k), [1.0], np.zeros(n)))
    u = np.concatenate((np.zeros(k), [1.0], np.ones(n)))
    return sp.triu(P, format="csc"), q, A, l, u


def lasso(n, seed=1, ratio=10):
    """n features, m = ratio * n rows: min y'y/2 + lam 1't, y = Ax - b, -t <= x <= t."""
    rng = np.random.default_rng(seed)
    m = ratio * n
    Ad = _randn(rng, m, n, 0.15)
    x_true = rng.standard_normal(n) * (rng.random(n) > 0.5) / np.sqrt(n)
    b = Ad @ x_true + rng.standard_normal(m)
    lam = 0.2 * np.abs(Ad.T @ b).max()
    P = sp.block_diag((sp.csc_matrix((n, n)), sp.eye(m), sp.csc_matrix((n, n))), format="csc")
    q = np.concatenate((np.zeros(n + m), lam * np.ones(n)))
    A = sp.bmat([[Ad, -sp.eye(m), None], [sp.eye(n), None, -sp.eye(n)], [sp.eye(n), None, sp.eye(n)]], format="csc")
    l = np.concatenate((b, -INF * np.ones(n), np.zeros(n)))
    u = np.concatenate((b, np.zeros(n), INF * np.ones(n)))
    return sp.triu(P, format="csc"), q, A, l, u


def svm(n, seed=1):
    """n features, m = 10 n points: min x'x + lam 1't, t >= diag(b) A x + 1, t >= 0."""
    rng = np.random.default_rng(seed)
    m = 10 * n
    b = np.where(np.arange(m) < m // 2, 1.0, -1.0)
    Ad = _randn(rng, m, n, 0.15)
    Ad = Ad + sp.diags(b / n) @ sp.csc_matrix(Ad != 0, dtype=float)
    P = sp.block_diag((2 * sp.eye(n), sp.csc_matrix((m, m))), format="csc")
    q = np.concatenate((np.zeros(n), np.ones(m)))
    A = sp.bmat([[sp.diags(b) @ Ad, -sp.eye(m)], [None, sp.eye(m)]], format="csc")
    l = np.concatenate((-INF * np.ones(m), np.zeros(m)))
    u = np.concatenate((-np.ones(m), INF * np.ones(m)))
    return sp.triu(P, format="csc"), q, A, l, u


def control(nx, seed=1, T=10):
    """MPC: nx states, nx/2 inputs, horizon T, box bounds on states and inputs."""
    rng = np.random.default_rng(seed)
    nu = max(nx // 2, 1)
    Ad = np.eye(nx) + 0.1 * rng.standard_normal((nx, nx))
    Ad /= max(1.0, np.abs(np.linalg.eigvals(Ad)).max())
    Bd = rng.standard_normal((nx, nu))
    Q = sp.diags(rng.random(nx) * 10)
    R = 0.1 * sp.eye(nu)
    x0 = rng.standard_normal(nx) * 0.5
    P = sp.block_diag([Q] * (T + 1) + [R] * T, format="csc")
    q = np.zeros((T + 1) * nx + T * nu)
    Ax = sp.kron(sp.eye(T + 1), -sp.eye(nx)) + sp.kron(sp.eye(T + 1, k=-1), sp.csc_matrix(Ad))
    Bu = sp.kron(sp.vstack([sp.csc_matrix((1, T)), sp.eye(T)]), sp.csc_matrix(Bd))
    Aeq = sp.hstack([Ax, Bu])
    A = sp.vstack([Aeq, sp.eye((T + 1) * nx + T * nu)], format="csc")
    leq = np.concatenate((-x0, np.zeros(T * nx)))
    bound = np.concatenate((np.full((T + 1) * nx, 5.0), np.full(T * nu, 1.0)))
    return sp.triu(P, format="csc"), q, A, np.concatenate((leq, -bound)), np.concatenate((leq, bound))


def blocks(k, seed=1, size=10):
    """k independent dense blocks of ``size`` variables and constraints."""
    rng = np.random.default_rng(seed)
    Ps, As = [], []
    for _ in range(k):
        upper = np.triu(rng.standard_normal((size, size)), 1)
        block = upper + upper.T
        block += np.diag(np.abs(block).sum(axis=1) + 1.0)
        Ps.append(block)
        As.append(rng.standard_normal((size, size)))
    P = sp.block_diag(Ps, format="csc")
    A = sp.block_diag(As, format="csc")
    center = A @ rng.standard_normal(k * size)
    return sp.triu(P, format="csc"), rng.standard_normal(k * size), A, center - 1.0, center + 1.0


def banded(n, seed=2):
    rng = np.random.default_rng(seed)
    P = sp.diags([4.0 * np.ones(n), -np.ones(n - 1), -np.ones(n - 1)], [0, 1, -1], format="csc")
    A = sp.diags([np.ones(n), 0.5 * np.ones(n - 1)], [0, 1], format="csc")
    center = A @ rng.standard_normal(n)
    return sp.triu(P, format="csc"), rng.standard_normal(n), A, center - 1.0, center + 1.0


GENERATORS = {"portfolio": portfolio, "lasso": lasso, "svm": svm, "control": control, "blocks": blocks, "banded": banded}


def make(name):
    kind, _, size = name.partition(":")
    return GENERATORS[kind](int(size))

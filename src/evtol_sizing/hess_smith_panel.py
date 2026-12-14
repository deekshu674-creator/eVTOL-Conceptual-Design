"""Exact 2D Hess-Smith constant-source + global-vortex panel solver for NACA 4-digit airfoils."""

from __future__ import annotations

import numpy as np
import scipy.linalg as la


def naca4_geometry(
    m: float, p: float, t: float, n_panels: int = 200
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate closed-trailing-edge cosine-clustered NACA 4-digit airfoil coordinates.

    Uses the exact closed-TE quartic coefficient ``a4 = -0.1036`` so the trailing-edge
    Kutta condition closes without finite-gap leakage, ordered clockwise from lower TE -> LE -> upper TE.
    """
    if n_panels < 10 or n_panels % 2 != 0:
        raise ValueError("n_panels must be an even integer >= 10.")
    n_half = n_panels // 2
    beta = np.linspace(0.0, np.pi, n_half + 1)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = (t / 0.20) * (
        0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4
    )
    yc = np.zeros_like(x)
    dyc = np.zeros_like(x)
    if m > 0.0 and p > 0.0:
        m1 = x <= p
        m2 = ~m1
        yc[m1] = (m / p**2) * (2.0 * p * x[m1] - x[m1] ** 2)
        dyc[m1] = (2.0 * m / p**2) * (p - x[m1])
        yc[m2] = (m / (1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * x[m2] - x[m2] ** 2)
        dyc[m2] = (2.0 * m / (1.0 - p) ** 2) * (p - x[m2])
    th = np.arctan(dyc)
    xu = x - yt * np.sin(th)
    yu = yc + yt * np.cos(th)
    xl = x + yt * np.sin(th)
    yl = yc - yt * np.cos(th)
    x_panel = np.concatenate([xl[::-1], xu[1:]])
    y_panel = np.concatenate([yl[::-1], yu[1:]])
    return x_panel, y_panel, x, yc


def hess_smith_solve(
    m: float, p: float, t: float, alpha_deg: float, n_panels: int = 200
) -> dict[str, np.ndarray | float]:
    """Solve 2D inviscid incompressible potential flow via the Hess-Smith (1967) panel formulation.

    Discretizes the contour into ``N`` constant-strength source panels ``q_j`` plus one uniform
    bound vortex sheet strength ``gamma``, enforcing zero normal velocity at all ``N`` panel
    midpoints and the exact tangential-velocity Kutta condition ``V_{t,1} + V_{t,N} = 0``.
    """
    x_pts, y_pts, _, _ = naca4_geometry(m, p, t, n_panels=n_panels)
    n = len(x_pts) - 1
    x1, y1 = x_pts[:-1], y_pts[:-1]
    x2, y2 = x_pts[1:], y_pts[1:]
    xc = 0.5 * (x1 + x2)
    yc = 0.5 * (y1 + y2)
    s_len = np.hypot(x2 - x1, y2 - y1)
    theta = np.arctan2(y2 - y1, x2 - x1)
    sin_t, cos_t = np.sin(theta), np.cos(theta)
    al = np.radians(alpha_deg)

    a_nn = np.zeros((n, n))
    a_nt = np.zeros((n, n))
    b_tn = np.zeros((n, n))
    b_tt = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if i == j:
                b_nn_ij = 0.5
                b_tn_ij = 0.0
            else:
                dx = (xc[i] - x1[j]) * cos_t[j] + (yc[i] - y1[j]) * sin_t[j]
                dy = -(xc[i] - x1[j]) * sin_t[j] + (yc[i] - y1[j]) * cos_t[j]
                r1_sq = dx**2 + dy**2
                r2_sq = (dx - s_len[j]) ** 2 + dy**2
                beta_ij = np.arctan2(dy, dx - s_len[j]) - np.arctan2(dy, dx)
                beta_ij = (beta_ij + np.pi) % (2.0 * np.pi) - np.pi
                ln_r = 0.5 * np.log(r2_sq / r1_sq)
                u_s = -ln_r / (2.0 * np.pi)
                v_s = beta_ij / (2.0 * np.pi)
                dth = theta[i] - theta[j]
                b_tn_ij = u_s * np.cos(dth) + v_s * np.sin(dth)
                b_nn_ij = -u_s * np.sin(dth) + v_s * np.cos(dth)
            a_nn[i, j] = b_nn_ij
            b_tn[i, j] = b_tn_ij
            a_nt[i, j] = -b_tn_ij
            b_tt[i, j] = b_nn_ij

    m_sys = np.zeros((n + 1, n + 1))
    rhs = np.zeros(n + 1)
    m_sys[:n, :n] = a_nn
    m_sys[:n, n] = np.sum(a_nt, axis=1)
    rhs[:n] = np.sin(theta - al)

    # Kutta condition: equal speed (opposite tangential direction) on lower & upper TE panels
    m_sys[n, :n] = b_tn[0, :] + b_tn[n - 1, :]
    m_sys[n, n] = np.sum(b_tt[0, :] + b_tt[n - 1, :])
    rhs[n] = -(np.cos(theta[0] - al) + np.cos(theta[n - 1] - al))

    sol = la.solve(m_sys, rhs)
    q = sol[:n]
    gamma = float(sol[n])

    vt = np.cos(theta - al) + b_tn @ q + gamma * np.sum(b_tt, axis=1)
    cp = 1.0 - vt**2
    gamma_tot = gamma * float(np.sum(s_len))
    cl_kutta = 2.0 * gamma_tot

    fx = -cp * (-sin_t) * s_len
    fy = -cp * (cos_t) * s_len
    cl_pressure = float(fy @ np.cos(al) - fx @ np.sin(al)) if np.ndim(fy) == 0 else float(
        np.sum(fy) * np.cos(al) - np.sum(fx) * np.sin(al)
    )
    # Standard aerodynamic pitching moment convention (nose-up positive: +fy aft of c/4 is nose-down < 0)
    cm_c4 = -float(np.sum((xc - 0.25) * fy - yc * fx))
    return {
        "xc": xc,
        "yc": yc,
        "Vt": vt,
        "Cp": cp,
        "Cl": float(cl_kutta),
        "Cl_pressure": cl_pressure,
        "Cm_c4": cm_c4,
        "Cp_min": float(np.min(cp)),
        "kutta_residual": float(abs(vt[0] + vt[n - 1])),
    }

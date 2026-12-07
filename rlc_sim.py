"""rlc_sim.py - series RLC free discharge: Euler, Feynman-Newton (lagged / centered) and RK4.

Circuit: capacitor C, inductor L, resistor R in series, closed at t = 0 with q(0) = 0, i(0) = I0.
State: charge q (C) and current i (A).  L di/dt = -R i - q/C,  dq/dt = i.
All quantities in SI units.
"""
import numpy as np

L, C, I0 = 1e-3, 1e-6, 0.2
W0 = 1.0 / np.sqrt(L * C)          # natural angular frequency (rad/s)
RC = 2.0 * np.sqrt(L / C)          # critical resistance (ohm)
E0 = 0.5 * L * I0 ** 2             # initial energy (J)
T0 = 2 * np.pi / W0                # undamped period (s)


def accel(q, i, R):
    """di/dt for the free discharge."""
    return (-R * i - q / C) / L


def euler(R, h, N):
    q = np.zeros(N + 1); i = np.zeros(N + 1); i[0] = I0
    for n in range(N):
        q[n + 1] = q[n] + h * i[n]
        i[n + 1] = i[n] + h * accel(q[n], i[n], R)
    return q, i


def fn_lagged(R, h, N):
    """Staggered Feynman-Newton; resistive term uses the half-step current (lags half a step)."""
    q = np.zeros(N + 1); i = np.zeros(N + 1); i[0] = I0
    v = I0 + 0.5 * h * accel(0.0, I0, R)          # i at t = h/2
    for n in range(N):
        q[n + 1] = q[n] + h * v
        a = accel(q[n + 1], v, R)
        i[n + 1] = v + 0.5 * h * a
        v = v + h * a
    return q, i


def fn_centered(R, h, N):
    """Staggered Feynman-Newton with a time-centered resistive term (Crank-Nicolson on R i)."""
    q = np.zeros(N + 1); i = np.zeros(N + 1); i[0] = I0
    v = I0 + 0.5 * h * accel(0.0, I0, R)
    k = 0.5 * h * R / L
    for n in range(N):
        q[n + 1] = q[n] + h * v
        vn = (v * (1.0 - k) - h * q[n + 1] / (L * C)) / (1.0 + k)
        i[n + 1] = 0.5 * (v + vn)
        v = vn
    return q, i


def rk4(R, h, N):
    q = np.zeros(N + 1); i = np.zeros(N + 1); i[0] = I0
    for n in range(N):
        qn, in_ = q[n], i[n]
        k1q, k1i = in_, accel(qn, in_, R)
        k2q, k2i = in_ + 0.5 * h * k1i, accel(qn + 0.5 * h * k1q, in_ + 0.5 * h * k1i, R)
        k3q, k3i = in_ + 0.5 * h * k2i, accel(qn + 0.5 * h * k2q, in_ + 0.5 * h * k2i, R)
        k4q, k4i = in_ + h * k3i, accel(qn + h * k3q, in_ + h * k3i, R)
        q[n + 1] = qn + h / 6 * (k1q + 2 * k2q + 2 * k3q + k4q)
        i[n + 1] = in_ + h / 6 * (k1i + 2 * k2i + 2 * k3i + k4i)
    return q, i


def analytical(R, t):
    """Closed-form q(t), i(t) for the three damping regimes."""
    al = R / (2 * L)
    if R < RC - 1e-9:
        wd = np.sqrt(W0 ** 2 - al ** 2)
        i = I0 * np.exp(-al * t) * (np.cos(wd * t) - al / wd * np.sin(wd * t))
        q = I0 / wd * np.exp(-al * t) * np.sin(wd * t)
    elif abs(R - RC) < 1e-9:
        i = I0 * (1 - al * t) * np.exp(-al * t); q = I0 * t * np.exp(-al * t)
    else:
        b = np.sqrt(al ** 2 - W0 ** 2); sp, sm = -al + b, -al - b
        i = I0 / (2 * b) * (sp * np.exp(sp * t) - sm * np.exp(sm * t))
        q = I0 / (2 * b) * (np.exp(sp * t) - np.exp(sm * t))
    return q, i


def energy(q, i):
    return 0.5 * L * i ** 2 + q ** 2 / (2 * C)


METHODS = {"Euler": euler, "Feynman-Newton (lagged)": fn_lagged,
           "Feynman-Newton (centered)": fn_centered, "RK4": rk4}
EVALS_PER_STEP = {"Euler": 1, "Feynman-Newton (lagged)": 1, "Feynman-Newton (centered)": 1, "RK4": 4}


def errors(method, R, h, T=1e-3):
    """Relative errors of current (eps_i) and energy (eps_E) over [0, T]."""
    N = int(round(T / h)); t = np.arange(N + 1) * h
    qe, ie = analytical(R, t)
    q, i = METHODS[method](R, h, N)
    eps_i = np.max(np.abs(i - ie)) / np.max(np.abs(ie))
    eps_E = np.max(np.abs(energy(q, i) - energy(qe, ie))) / E0
    return eps_i, eps_E


def one_step_matrix(method, R, h):
    """Linear one-step map of the free (source-free) system; for stability analysis."""
    A = np.array([[0.0, 1.0], [-1.0 / (L * C), -R / L]])
    I2 = np.eye(2)
    if method == "Euler":
        return I2 + h * A
    if method == "RK4":
        hA = h * A
        return I2 + hA + hA @ hA / 2 + hA @ hA @ hA / 6 + hA @ hA @ hA @ hA / 24
    # staggered: state (q_n, i_{n+1/2}); q' = q + h v ; v' from the current-update rule
    if method == "Feynman-Newton (lagged)":
        # v' = v + h(-R v - q'/C)/L,  q' = q + h v
        Mq = np.array([1.0, h]);                       # q' row
        Mv = np.array([0.0, 1.0 - h * R / L]) - h / (L * C) * Mq
        return np.vstack([Mq, Mv])
    if method == "Feynman-Newton (centered)":
        k = 0.5 * h * R / L
        Mq = np.array([1.0, h])
        Mv = (np.array([0.0, 1.0 - k]) - h / (L * C) * Mq) / (1.0 + k)
        return np.vstack([Mq, Mv])
    raise ValueError(method)


def spectral_radius(method, R, h):
    return np.max(np.abs(np.linalg.eigvals(one_step_matrix(method, R, h))))


def stability_limit(method, R, hmin=1e-9, hmax=1e-2, tol=1e-12):
    """Largest h below which the spectral radius stays <= 1 (first crossing on a log grid, refined)."""
    grid = np.logspace(np.log10(hmin), np.log10(hmax), 4000)
    rho = np.array([spectral_radius(method, R, h) for h in grid])
    bad = np.where(rho > 1 + tol)[0]
    if len(bad) == 0:
        return np.inf
    lo, hi = (grid[bad[0] - 1] if bad[0] > 0 else hmin), grid[bad[0]]
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        if spectral_radius(method, R, mid) > 1 + tol: hi = mid
        else: lo = mid
    return lo

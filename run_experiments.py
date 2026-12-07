"""Reproduces experiments E1-E5 and the local-error check of the manuscript. Output: results/*.csv"""
import csv, time, statistics, os
import numpy as np
import rlc_sim as r

OUT = "results"; os.makedirs(OUT, exist_ok=True)
M = list(r.METHODS); RS = {"R=0": 0.0, "R=5": 5.0, "R=Rc": r.RC, "R=3Rc": 3 * r.RC}
H = [4e-6 * 2 ** -k for k in range(6)]          # 4 us ... 0.125 us

def save(name, header, rows):
    with open(f"{OUT}/{name}", "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)

# E1: errors at the reference step, 1 ms
rows = [[m, k, *r.errors(m, R, 0.5e-6)] for m in M for k, R in RS.items()]
save("E1_errors_h0.5us.csv", ["method", "case", "eps_i", "eps_E"], rows)

# E2: convergence, fitted order over the three smallest steps
rows, orders = [], []
for m in M:
    for k, R in RS.items():
        e = np.array([r.errors(m, R, h) for h in H])
        rows += [[m, k, h * 1e6, *e[j]] for j, h in enumerate(H)]
        p = [np.polyfit(np.log(H[-3:]), np.log(e[-3:, c]), 1)[0] for c in (0, 1)]
        orders.append([m, k, *p])
save("E2_convergence.csv", ["method", "case", "h_us", "eps_i", "eps_E"], rows)
save("E2_orders.csv", ["method", "case", "order_eps_i", "order_eps_E"], orders)

# E3: lossless energy over 20 ms at h = 0.5 us and 20 us
rows = []
for h, ms in [(0.5e-6, ["Euler", "Feynman-Newton (lagged)", "RK4"]), (20e-6, ["Feynman-Newton (lagged)", "RK4"])]:
    N = int(round(20e-3 / h))
    for m in ms:
        with np.errstate(all="ignore"):
            q, i = r.METHODS[m](0.0, h, N)
        E = r.energy(q, i) / r.E0
        rows.append([m, h * 1e6, r.W0 * h, np.max(np.abs(E - 1)), E[-1]])
save("E3_lossless_energy_20ms.csv", ["method", "h_us", "theta", "max_abs_dev", "final_E_over_E0"], rows)

# E4: largest stable step (spectral radius <= 1)
rows = [[m, k, r.stability_limit(m, R) * 1e6] for m in M for k, R in {**RS, "R=5000": 5000.0}.items()]
save("E4_stability_limits_us.csv", ["method", "case", "h_max_us"], rows)

# E5: cost, median of 30 runs of 2000 steps at R = 5 ohm; accuracy at equal evaluations
rows = []
for m in M:
    t = []
    for _ in range(30):
        t0 = time.perf_counter(); r.METHODS[m](5.0, 0.5e-6, 2000); t.append((time.perf_counter() - t0) * 1e3)
    rows.append([m, r.EVALS_PER_STEP[m], statistics.median(t)])
save("E5_cpu_time_2000_steps_ms.csv", ["method", "evals_per_step", "cpu_ms_median"], rows)
rows = []
for m in M:
    for h in H:
        N = int(round(1e-3 / h)); rows.append([m, h * 1e6, N * r.EVALS_PER_STEP[m], *r.errors(m, 5.0, h)])
save("E5_accuracy_vs_cost_R5.csv", ["method", "h_us", "evals", "eps_i", "eps_E"], rows)

# Local error of the first step from the exact initial state, R = 5 ohm
rows = []
for m in ["Feynman-Newton (lagged)", "Feynman-Newton (centered)"]:
    e = []
    for h in H:
        _, i = r.METHODS[m](5.0, h, 1); e.append(abs(i[1] - r.analytical(5.0, np.array([h]))[1][0]))
    rows += [[m, h * 1e6, e[j], (e[j - 1] / e[j] if j else "")] for j, h in enumerate(H)]
save("local_error_one_step_R5.csv", ["method", "h_us", "abs_error", "ratio_to_previous_h"], rows)
print("done")

# Series RLC simulation: Euler, Feynman-Newton (lagged and centered), RK4

Code and results for the manuscript "Python Simulation of a Series Resistor-Inductor-Capacitor Circuit with Euler, Feynman-Newton, and Runge-Kutta Methods".

## Files
- `rlc_sim.py`: the four methods, the analytical solutions, error measures, energy, one-step matrices and stability limits.
- `run_experiments.py`: reproduces experiments E1-E5 and the local-error check; writes CSV files to `results/`.
- `results/`: CSV tables produced by `run_experiments.py`.

## Run
    pip install numpy
    python run_experiments.py      # about 2 s

## Circuit
L = 1 mH, C = 1 uF, q(0) = 0, i(0) = 0.2 A, source V = 0. Cases R = 0, 5, 63.25 (critical), 189.7 ohm; reference step 0.5 us.

## Environment of the reported timings
Linux cloud virtual machine, Intel Xeon 2.30 GHz (2 virtual cores), 7.8 GiB memory, Python 3.13.18, NumPy 2.5.3, Matplotlib 3.11.2. CPU times (E5) depend on the machine; the other results do not.

## Note
The figures of the manuscript were drawn with Matplotlib from the same functions; the plotting script is not part of this package.

Repository DOI/URL: to be added by the authors after deposit.

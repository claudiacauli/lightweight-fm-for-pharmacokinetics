"""
One-compartment pharmacokinetic model.

Extracted from CBE30338 notebook 03.05 by Jeff Kantor (Notre Dame).
Solves the ODE:  V * dC/dt = u(t) - Q * C(t)

Where:
    V = plasma volume [L]
    Q = clearance rate [L/h]
    C = antibiotic concentration in blood [mg/L]
    u(t) = drug input rate [mg/h]
"""

import numpy as np
from scipy.integrate import solve_ivp

# Therapeutic thresholds [mg/L]
MIC = 5.0   # Minimum Inhibitory Concentration
MBC = 8.0   # Minimum Bactericidal Concentration


def simulate_pk(
    V: float,
    Q: float,
    dose: float,
    dose_duration: float,
    t_final: float,
    C_initial: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate one-compartment pharmacokinetic model.

    Parameters
    ----------
    V : float
        Plasma volume [L]. Must be > 0.
    Q : float
        Clearance rate [L/h]. Must be >= 0.
    dose : float
        Total drug dose [mg]. Must be >= 0.
    dose_duration : float
        Duration of intravenous infusion [h]. Must be > 0.
    t_final : float
        Total simulation time [h]. Must be > 0.
    C_initial : float, optional
        Initial plasma concentration [mg/L]. Default 0.0.

    Returns
    -------
    t : np.ndarray
        Time points [h].
    C : np.ndarray
        Concentration at each time point [mg/L].
    """
    # Drug input rate: constant during infusion, zero after
    dose_rate = dose / dose_duration

    def u(t: float) -> float:
        return dose_rate if t <= dose_duration else 0.0

    def rhs(t: float, C: float) -> float:
        return (u(t) - Q * C) / V

    # Use enough points to capture the dosing discontinuity
    n_points = max(1000, int(t_final * 100))
    t_eval = np.linspace(0, t_final, n_points)

    sol = solve_ivp(
        rhs,
        [0, t_final],
        [C_initial],
        t_eval=t_eval,
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
        max_step=min(dose_duration / 10, t_final / 100) if dose_duration > 0 else t_final / 100,
    )

    if not sol.success:
        raise RuntimeError(f"ODE solver failed: {sol.message}")

    return sol.t, sol.y[0]

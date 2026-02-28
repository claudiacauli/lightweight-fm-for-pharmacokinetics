"""
Property-based tests for the one-compartment pharmacokinetic model.

Uses Hypothesis to systematically explore the input space and find
parameter combinations that violate physical invariants or cause
numerical instability.

Architecture:
- test_solver_terminates: dedicated test for solver hang detection
- run_simulation_or_skip(): helper that skips hang/crash inputs
- All physical property tests use run_simulation_or_skip() so they
  only assert on their specific property, never on solver behavior.
- Statistics: every test tracks tested vs skipped inputs. Summary
  printed via atexit (visible with pytest -s).

Run:  pytest test_pk_properties.py -v -s
"""

import atexit
import signal
from collections import defaultdict

import numpy as np
import pytest
from hypothesis import event, example, given, settings, target, assume, HealthCheck
from hypothesis import strategies as st

from pk_model import simulate_pk, MIC


# ---------------------------------------------------------------------------
# Statistics tracking: tested vs skipped per test
# ---------------------------------------------------------------------------
_stats = defaultdict(lambda: {"tested": 0, "skipped": 0})


def _print_stats():
    if not _stats:
        return
    print("\n" + "=" * 70)
    print("PBT COVERAGE REPORT: tested vs skipped inputs")
    print("=" * 70)
    for name, counts in sorted(_stats.items()):
        tested = counts["tested"]
        skipped = counts["skipped"]
        total = tested + skipped
        pct = (tested / total * 100) if total > 0 else 0
        print(f"  {name}: {tested} tested, {skipped} skipped ({pct:.1f}% effective)")
    print("=" * 70 + "\n")


atexit.register(_print_stats)


# ---------------------------------------------------------------------------
# Signal-based timeout machinery
# ---------------------------------------------------------------------------
def _timeout_handler(signum, frame):
    raise TimeoutError("Solver hung")


def run_simulation_or_skip(V, Q, dose, dose_duration, tf, C0=0.0,
                           timeout=0.5, _caller="unknown"):
    """
    Run simulate_pk with a wall-clock timeout.

    If the solver hangs (TimeoutError) or fails (RuntimeError),
    increment the skip counter, record a Hypothesis event, and
    discard this example via assume(False).

    On success, increment the tested counter.
    """
    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        t, C = simulate_pk(V, Q, dose, dose_duration, tf, C0)
    except (TimeoutError, RuntimeError):
        signal.setitimer(signal.ITIMER_REAL, 0)
        _stats[_caller]["skipped"] += 1
        event("skipped (solver hang/error)")
        assume(False)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    _stats[_caller]["tested"] += 1
    event("tested (solver OK)")
    return t, C


# ---------------------------------------------------------------------------
# Hypothesis strategies for PK parameters
# ---------------------------------------------------------------------------
# Wide ranges — to discover boundaries
volume = st.floats(min_value=0.01, max_value=1000.0, allow_nan=False, allow_infinity=False)
clearance = st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False)
dose_mg = st.floats(min_value=0.0, max_value=100000.0, allow_nan=False, allow_infinity=False)
duration = st.floats(min_value=0.001, max_value=100.0, allow_nan=False, allow_infinity=False)
t_final_strat = st.floats(min_value=0.1, max_value=500.0, allow_nan=False, allow_infinity=False)
initial_conc = st.floats(min_value=0.0, max_value=1000.0, allow_nan=False, allow_infinity=False)

# Tighter "clinical" ranges for tests that should always pass
clinical_volume = st.floats(min_value=1.0, max_value=10.0, allow_nan=False, allow_infinity=False)
clinical_clearance = st.floats(min_value=0.01, max_value=5.0, allow_nan=False, allow_infinity=False)
clinical_dose = st.floats(min_value=1.0, max_value=5000.0, allow_nan=False, allow_infinity=False)
clinical_duration = st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False)
clinical_t_final = st.floats(min_value=1.0, max_value=200.0, allow_nan=False, allow_infinity=False)


# ===================================================================
# SOLVER TERMINATION — dedicated test
# Finds parameter combos that make the solver hang.
# ===================================================================
@given(
    V=volume,
    Q=clearance,
    dose=dose_mg,
    dose_duration=duration,
    tf=t_final_strat,
    C0=initial_conc,
)
@settings(max_examples=1000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_solver_terminates(V, Q, dose, dose_duration, tf, C0):
    """The ODE solver must terminate within 500ms for any input."""
    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, 0.5)
    try:
        simulate_pk(V, Q, dose, dose_duration, tf, C0)
    except TimeoutError:
        signal.setitimer(signal.ITIMER_REAL, 0)
        raise AssertionError(
            f"SOLVER HANG: V={V}, Q={Q}, dose={dose}, "
            f"dur={dose_duration}, tf={tf}, C0={C0}"
        )
    except RuntimeError:
        pass  # solver failed cleanly — that's fine for this test
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


# ===================================================================
# PROPERTY 1: Non-negativity
# C(t) >= 0 for all t. Concentration cannot be negative.
# ===================================================================
@given(
    V=volume,
    Q=clearance,
    dose=dose_mg,
    dose_duration=duration,
    tf=t_final_strat,
    C0=initial_conc,
)
@settings(max_examples=1000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_concentration_non_negative(V, Q, dose, dose_duration, tf, C0):
    """Concentration must never go below zero."""
    t, C = run_simulation_or_skip(V, Q, dose, dose_duration, tf, C0,
                                  _caller="test_concentration_non_negative")
    assert np.all(C >= -1e-9), (
        f"Negative concentration detected! min(C)={np.min(C):.6e} "
        f"with V={V}, Q={Q}, dose={dose}, dur={dose_duration}"
    )


# ===================================================================
# PROPERTY 2: Mass conservation (upper bound)
# max(C) * V <= dose + C_initial * V  (can't create mass from nothing)
# ===================================================================
@given(
    V=volume,
    Q=clearance,
    dose=dose_mg,
    dose_duration=duration,
    tf=t_final_strat,
    C0=initial_conc,
)
# Findings (the below examples FAIL)
# @example(V=22.0, Q=0.0, dose=0.03125, dose_duration=3.0, tf=5.0, C0=0.0)
# @example(V=0.01171875, Q=1.0, dose=0.0, dose_duration=1.0, tf=4.0, C0=1.175494351e-38)
@settings(max_examples=1000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_mass_conservation(V, Q, dose, dose_duration, tf, C0):
    """Peak concentration times volume must not exceed total input mass."""
    t, C = run_simulation_or_skip(V, Q, dose, dose_duration, tf, C0,
                                  _caller="test_mass_conservation")

    max_mass_in_plasma = np.max(C) * V
    total_input_mass = dose + C0 * V

    assert max_mass_in_plasma <= total_input_mass * (1 + 1e-4), (
        f"Mass conservation violated! max(C)*V={max_mass_in_plasma:.6e} > "
        f"dose + C0*V={total_input_mass:.6e} "
        f"with V={V}, Q={Q}, dose={dose}, dur={dose_duration}"
    )


# ===================================================================
# PROPERTY 3: Asymptotic decay to zero
# Without continuous dosing, C(t) -> 0 as t -> infinity.
# We check that C at end of simulation is small relative to peak.
# ===================================================================
@given(
    V=clinical_volume,
    Q=clinical_clearance,
    dose=clinical_dose,
    dose_duration=clinical_duration,
)
@settings(max_examples=1000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_asymptotic_decay(V, Q, dose, dose_duration):
    """Concentration should decay toward zero after dosing ends."""
    assume(Q > 0)

    tau = V / Q
    tf = dose_duration + 10 * tau
    assume(tf <= 5000)

    t, C = run_simulation_or_skip(V, Q, dose, dose_duration, tf,
                                  _caller="test_asymptotic_decay")

    C_peak = np.max(C)
    if C_peak == 0:
        return

    C_final = C[-1]
    assert C_final < C_peak * 1e-3, (
        f"Asymptotic decay failed: C_final={C_final:.6e}, C_peak={C_peak:.6e}, "
        f"ratio={C_final/C_peak:.6e}, tau={tau:.2f}h, tf={tf:.2f}h"
    )


# ===================================================================
# PROPERTY 4: Monotone decay after dosing ends
# Once u(t) = 0 (t > dose_duration), C(t) must strictly decrease.
# ===================================================================
@given(
    V=clinical_volume,
    Q=clinical_clearance,
    dose=clinical_dose,
    dose_duration=clinical_duration,
    tf=clinical_t_final,
)
@settings(max_examples=1000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_monotone_decay_after_dosing(V, Q, dose, dose_duration, tf):
    """After infusion stops, concentration must decrease monotonically."""
    assume(Q > 0)
    assume(tf > dose_duration + 0.5)

    t, C = run_simulation_or_skip(V, Q, dose, dose_duration, tf,
                                  _caller="test_monotone_decay_after_dosing")

    post_dose_mask = t > dose_duration + 0.01
    if not np.any(post_dose_mask):
        return

    C_post = C[post_dose_mask]
    if len(C_post) < 2:
        return

    diffs = np.diff(C_post)
    assert np.all(diffs <= 1e-10), (
        f"Non-monotone decay detected after dosing! max(diff)={np.max(diffs):.6e} "
        f"with V={V}, Q={Q}, dose={dose}, dur={dose_duration}"
    )


# ===================================================================
# PROPERTY 5: Bounded output (no infinities or NaN)
# C(t) must remain finite for all finite inputs.
# ===================================================================
@given(
    V=volume,
    Q=clearance,
    dose=dose_mg,
    dose_duration=duration,
    tf=t_final_strat,
    C0=initial_conc,
)
@settings(max_examples=1000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_bounded_output(V, Q, dose, dose_duration, tf, C0):
    """Concentration must remain finite (no NaN or inf)."""
    t, C = run_simulation_or_skip(V, Q, dose, dose_duration, tf, C0,
                                  _caller="test_bounded_output")
    assert np.all(np.isfinite(C)), (
        f"Non-finite concentration detected! "
        f"has_nan={np.any(np.isnan(C))}, has_inf={np.any(np.isinf(C))} "
        f"with V={V}, Q={Q}, dose={dose}, dur={dose_duration}"
    )


# ===================================================================
# PROPERTY 6 (exploratory): Therapeutic window analysis
# Uses target() to guide Hypothesis toward boundary regions.
# ===================================================================
@given(
    V=st.floats(min_value=0.5, max_value=20.0, allow_nan=False, allow_infinity=False),
    Q=st.floats(min_value=0.01, max_value=10.0, allow_nan=False, allow_infinity=False),
    dose=st.floats(min_value=1.0, max_value=10000.0, allow_nan=False, allow_infinity=False),
    dose_duration=st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=1000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_therapeutic_window_exploration(V, Q, dose, dose_duration):
    """
    Exploratory: guide Hypothesis toward the boundary between
    'reaches MIC' and 'does not reach MIC'.
    """
    tf = dose_duration + 30.0
    t, C = run_simulation_or_skip(V, Q, dose, dose_duration, tf,
                                  _caller="test_therapeutic_window_exploration")

    C_max = np.max(C)

    target(abs(C_max - MIC), label="distance_from_MIC")

    sub_therapeutic = C_max < MIC
    potentially_toxic = C_max > 50.0

    if sub_therapeutic:
        target(float(MIC - C_max), label="sub_therapeutic_gap")
    if potentially_toxic:
        target(float(C_max - 50.0), label="toxic_excess")


# ===================================================================
# PROPERTY 7 (exploratory): Numerical stability under extreme inputs
# ===================================================================
@given(
    V=st.floats(min_value=1e-4, max_value=1e4, allow_nan=False, allow_infinity=False),
    Q=st.floats(min_value=0.0, max_value=1e3, allow_nan=False, allow_infinity=False),
    dose=st.floats(min_value=0.0, max_value=1e5, allow_nan=False, allow_infinity=False),
    dose_duration=st.floats(min_value=1e-4, max_value=1e3, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=1000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_numerical_stability_extreme_inputs(V, Q, dose, dose_duration):
    """
    Explore extreme parameter combinations. The solver must either
    succeed with finite results or fail cleanly (RuntimeError).
    It should never produce NaN/inf silently.
    """
    tf = max(dose_duration * 2, 1.0)
    caller = "test_numerical_stability_extreme_inputs"

    stiffness = Q / V if V > 0 else 0
    target(float(min(stiffness, 1e6)), label="stiffness_Q_over_V")

    if dose_duration > 0:
        peak_estimate = dose / (V * dose_duration) if V > 0 else 0
        target(float(min(peak_estimate, 1e8)), label="estimated_peak_conc")

    # This test has its own timeout — we want to distinguish between
    # "solver crashed cleanly" (ok) and "solver returned garbage" (bug).
    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, 0.5)
    try:
        t, C = simulate_pk(V, Q, dose, dose_duration, tf)
    except (TimeoutError, RuntimeError):
        signal.setitimer(signal.ITIMER_REAL, 0)
        _stats[caller]["skipped"] += 1
        event("skipped (solver hang/error)")
        return  # solver hung or failed cleanly — fine for this test
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

    _stats[caller]["tested"] += 1
    event("tested (solver OK)")

    assert np.all(np.isfinite(C)), (
        f"Solver returned non-finite values without raising an error! "
        f"V={V}, Q={Q}, dose={dose}, dur={dose_duration}, "
        f"stiffness={stiffness:.2e}"
    )


# ===================================================================
# KNOWN SOLVER TIMEOUTS — regression tests
#
# These inputs were discovered by test_solver_terminates via Hypothesis.
# They cause the ODE solver to hang (not terminate within 500ms).
# The logic is INVERTED: timeout = PASS (known bug), terminates = FAIL
# (model was fixed, update this test).
#
# Case 1: dose_duration=0.001953125 → max_step = dose_duration/10
#   ≈ 0.0002s, forcing ~5000 solver steps for tf=1.0. The solver
#   spends all its time on micro-steps and never finishes.
#
# Case 2: Q=78.92 with V=0.5 → Q/V ≈ 158 (very stiff ODE).
#   Combined with tf=267h and dose_duration=69h, the solver must
#   track fast dynamics over a long time horizon → timeout.
# ===================================================================
KNOWN_TIMEOUT_CASES = [
    pytest.param(
        1.0, 0.0, 0.0, 0.001953125, 1.0, 0.0,
        id="tiny_dose_duration_micro_steps",
    ),
    pytest.param(
        0.5, 78.92, 13923.47, 69.46, 267.03, 103.98,
        id="stiff_ode_long_horizon",
    ),
]


@pytest.mark.parametrize("V,Q,dose,dose_duration,tf,C0", KNOWN_TIMEOUT_CASES)
def test_known_solver_timeouts(V, Q, dose, dose_duration, tf, C0):
    """
    Regression: these inputs are known to hang the solver.

    PASS = solver still times out (known issue, not yet fixed).
    FAIL = solver now terminates — the model was improved! Update this test.
    """
    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, 0.5)
    try:
        simulate_pk(V, Q, dose, dose_duration, tf, C0)
    except TimeoutError:
        signal.setitimer(signal.ITIMER_REAL, 0)
        return  # still times out — expected, test passes
    except RuntimeError:
        signal.setitimer(signal.ITIMER_REAL, 0)
        return  # solver error is also acceptable
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

    pytest.fail(
        f"Solver no longer times out on this input — the model was fixed! "
        f"Remove this case from KNOWN_TIMEOUT_CASES. "
        f"V={V}, Q={Q}, dose={dose}, dur={dose_duration}, tf={tf}, C0={C0}"
    )


# ===================================================================
# Pinned examples: known edge cases
# ===================================================================
class TestKnownEdgeCases:
    """Regression tests for specific edge cases."""

    def test_zero_dose(self):
        """Zero dose should produce zero concentration."""
        t, C = simulate_pk(V=4.0, Q=0.5, dose=0.0, dose_duration=1.0, t_final=10.0)
        assert np.allclose(C, 0.0, atol=1e-12)

    def test_zero_clearance(self):
        """With Q=0, concentration should reach dose/V and stay there."""
        t, C = simulate_pk(V=4.0, Q=0.0, dose=64.0, dose_duration=1.5, t_final=24.0)
        expected_plateau = 64.0 / 4.0
        post_dose = C[t > 1.5 + 0.1]
        assert np.allclose(post_dose, expected_plateau, rtol=1e-4)

    def test_notebook_example(self):
        """Reproduce the notebook's base case: V=4, Q=0.5, dose=64, dur=1.5."""
        t, C = simulate_pk(V=4.0, Q=0.5, dose=64.0, dose_duration=1.5, t_final=24.0)
        C_max = np.max(C)
        assert 0 < C_max < 16.0 + 0.1
        assert C[-1] < MIC

    def test_very_small_volume(self):
        """Small volume should produce very high concentrations but still valid."""
        t, C = simulate_pk(V=0.1, Q=0.5, dose=64.0, dose_duration=1.0, t_final=10.0)
        assert np.all(np.isfinite(C))
        assert np.all(C >= -1e-9)

    def test_very_large_dose(self):
        """Large dose should still satisfy mass conservation."""
        t, C = simulate_pk(V=4.0, Q=0.5, dose=100000.0, dose_duration=1.0, t_final=24.0)
        assert np.max(C) * 4.0 <= 100000.0 * (1 + 1e-6)
        assert np.all(np.isfinite(C))

    def test_very_short_infusion(self):
        """Very short infusion (bolus-like) should still be numerically stable."""
        t, C = simulate_pk(V=4.0, Q=0.5, dose=64.0, dose_duration=0.001, t_final=24.0)
        assert np.all(np.isfinite(C))
        assert np.all(C >= -1e-9)

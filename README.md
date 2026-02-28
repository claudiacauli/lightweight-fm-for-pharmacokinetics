# Lightweight Formal Methods for Pharmacokinetics

Using **property-based testing** to systematically discover which input parameters break a pharmacokinetic (PK) simulation model — before users do.

## Motivation

In physics-informed modelling for pharma, users supply parameters like plasma volumes, clearance rates, and dosages to numerical solvers. If a parameter is implausible — say an infusion duration of 0.001 hours — the simulation can silently diverge, hang indefinitely, or produce physically impossible results like negative drug concentrations or mass created from nothing.

These boundaries are rarely documented. Engineers discover them through trial and error in production.

This project applies **property-based testing** (PBT), a lightweight formal method, to find these boundaries automatically — and turn them into input guardrails and regression tests.

## What We Found

We tested a [one-compartment PK model](https://jckantor.github.io/CBE30338/03.05-One-Compartment-Pharmacokinetics.html) (`V·dC/dt = u(t) − Q·C`) using [Hypothesis](https://hypothesis.readthedocs.io/) against five physical invariants. Key findings:

| Finding | Cause | Impact |
|---|---|---|
| **Solver hang** | `dose_duration < ~0.002h` makes `max_step` microscopic → millions of solver steps | Simulation never returns |
| **Solver hang** | Large `t_final` + high `Q/V` ratio → stiff ODE for RK45 | Simulation never returns |
| **Mass violation** | `C0 ≈ 1e-38` (near float denorm limit) → solver amplifies by 8 orders of magnitude | Model creates mass from nothing |
| **Numerical noise** | `Q = 0` with small dose → tiny floating-point overshoot in mass balance | Negligible (0.000002%) but detectable |

These were found automatically by Hypothesis with zero domain knowledge — the tool explored the parameter space and shrunk failing cases to minimal reproducible examples. Longer runs with higher `max_examples` consistently uncover additional boundary regions; the findings above are from runs of 1000 examples per property.

## Properties Tested

### Safety Properties
_"Nothing bad ever happens."_

1. **Non-negativity** — `C(t) ≥ 0` for all `t`. Drug concentration cannot be negative.
2. **Mass conservation** — `max(C)·V ≤ dose + C₀·V`. The model cannot create mass from nothing.
3. **Bounded output** — `C(t)` remains finite for all finite `t`. No divergence to infinity.

### Bounded Liveness Properties
_"Something good eventually happens — within a finite bound."_

4. **Asymptotic decay** — `C(t) → 0` as `t → ∞` (without continuous dosing). The drug is eventually cleared.
5. **Monotone decay after dosing** — `C(t)` strictly decreases once dosing ends. No spurious rebounds.

### Termination
_"The computation halts."_

6. **Solver termination** — `solve_ivp` returns within 500ms for any input. Inputs that hang the solver are themselves a finding.

## Project Structure

```
├── pk_model.py                 # PK model extracted from CBE30338 notebook
├── test_pk_properties.py       # Property-based tests (Hypothesis + pytest)
```

## Running the Tests

```bash
pip install numpy scipy hypothesis pytest

# Run all property tests 
pytest test_pk_properties.py -v -s -k "not test_solver_terminates"

# Run a specific property
pytest test_pk_properties.py::test_concentration_non_negative -v -s

# Run solver termination (will fail — that's the point)
pytest test_pk_properties.py::test_solver_terminates -v -s

```

> **Note:** Each property test runs 1000 random inputs by default (`@settings(max_examples=1000)`). To run fewer examples for a quicker run, change the `max_examples` value directly in `test_pk_properties.py`.

> **Hypothesis database:** When Hypothesis finds an input combination that violates a test, it saves it in a local `.hypothesis/` directory. On subsequent runs, it will always replay those failing examples first. If you fix the model and want a fresh start, delete the `.hypothesis/` folder.

## The Approach: Lightweight FM for Scientific Models

This project sits at the lightweight end of the formal methods spectrum:

```
Fuzzing → Property-Based Testing → Bounded Model Checking → Deductive Verification
  ↑                ↑
  less effort       this project
  less guarantees
```

PBT doesn't *prove* correctness — it finds *counterexamples* efficiently. 
For scientific models where the solver is a black box (scipy's `solve_ivp`), this 
is the sweet spot: you can't formally verify through the solver, but you can 
systematically test physical invariants against thousands of randomly generated 
inputs and let the tool shrink failures to minimal cases that reveal the boundary.

The findings should feed directly into **input validation** — guardrails that 
reject parameter combinations known to break the model, with clear error messages 
for users.

## Context

Inspired by conversations with [Marco Quaglio](https://www.linkedin.com/in/marco-quaglio-a72223162/) (PolyModels Hub), who builds physics-informed models for pharma process development. The original PK model is from Jeff Kantor's [CBE30338 course](https://github.com/jckantor/CBE30338).


# AirRecover-AI — MILP v1.0 (Frozen Formulation)

This document records the frozen MILP v1.0 mathematical formulation for
Level 4 recovery optimization, arrived at through an iterative review
process (three critical corrections accepted), and tracks its
implementation status milestone by milestone.

**Status as of Milestone 2: formulation frozen; input preparation, sequencing
arc builder, complete MILP v1.0 model (C1--C11 + objective), CBC solver
integration, and solution extraction/validation implemented and tested.**

This document is additive to, and does not replace,
`docs/level_4_recovery_optimization_methodology.md`, which documents the
existing heuristic (`src/optimization/optimize_recovery.py`) that remains
unmodified and in production use.

## 1. Problem definition

Given a set of scheduled flights, available aircraft and disruption
information, determine: which flights operate vs. cancel, which
compatible aircraft operates each flight, the sequence of flights per
aircraft, the departure delay per operating flight, and the recovery plan
minimizing total expected disruption cost.

Key v1 assumptions:

- Aircraft can be reassigned freely among compatible flights.
- Multiple flights can be cancelled (no artificial cap).
- No ferry/repositioning flights.
- Aircraft assignment and cancellation decisions are first-stage
  (common across all disruption scenarios); delay outcomes are
  second-stage (scenario-dependent).
- `L_i` is a **soft** preferred delay threshold, not a hard operational
  limit; exceeding it is permitted but penalized via `e_i,omega`. No
  separate hard delay limit is modeled in v1 (no verified regulatory or
  operational limit exists in the current synthetic dataset).

## 2. Sets and parameters

| Symbol | Definition |
|---|---|
| F | Scheduled flights |
| K | Available aircraft |
| A_k | Feasible flight-to-flight sequencing arcs for aircraft k |
| Omega | Disruption scenarios (retained set Omega^+ = {omega : p_omega > 0}) |

| Symbol | Definition |
|---|---|
| S_i^dep, S_i^arr | Scheduled departure / arrival time |
| A_ik | Aircraft-flight compatibility (0/1) |
| P_k | Initial location of aircraft k |
| O_k | Initial availability time of aircraft k |
| R_ijk | Required turnaround time between flights i,j on aircraft k |
| R_ik^start | Initial preparation time for aircraft k to operate flight i |
| L_i | Preferred (soft) maximum delay |
| b_i,omega | Initial disruption delay under scenario omega |
| C_i^can | Cancellation cost (USD) |
| C_i^delay | Cost per minute of delay (USD) |
| C^penalty | Cost per minute of excess delay beyond L_i (USD) |
| p_omega | Probability/weight of scenario omega |
| U | Objective upper bound from the feasible all-cancelled incumbent (`sum_i C_i^can`) |
| D_{i,omega}^max | Objective-derived delay upper bound per flight i and retained scenario omega (`U / (p_omega * C_i^delay)`) |
| M_{i,j,k,omega}, M_ik^start | Big-M constants (turnaround Big-M is scenario-specific) |

All times in minutes from a common UTC reference. All costs in USD.

**Arc construction (A_k):** an arc (i,j) is included only if (1) aircraft
k is compatible with both flights, (2) destination(i) = origin(j), (3)
flight j is scheduled after flight i (time-forward, cycle-free). The
scheduled gap alone is NOT required to satisfy turnaround when
constructing the arc -- the turnaround constraint (C8) decides feasibility
via the delay variables.

## 3. Decision variables

| Variable | Domain | Meaning |
|---|---|---|
| x_ik | Binary | 1 if aircraft k operates flight i |
| y_i | Binary | 1 if flight i is cancelled |
| z_ijk | Binary | 1 if flight j immediately follows i on aircraft k |
| u_ik | Binary | 1 if flight i is first on aircraft k |
| v_ik | Binary | 1 if flight i is last on aircraft k |
| d_i,omega | Continuous >= 0 | Departure delay of flight i under scenario omega |
| e_i,omega | Continuous >= 0 | Excess delay of flight i beyond L_i under scenario omega (soft-threshold slack) |

`x, y, z, u, v` are first-stage (shared across all omega). `d, e` are
second-stage (scenario-dependent).

## 4. Objective function

    min Z = sum_omega p_omega * [ sum_i C_i^can * y_i
                                 + sum_i C_i^delay * d_i,omega
                                 + sum_i C^penalty * e_i,omega ]

Cancellation cost is counted once in expectation because `y_i` is
first-stage and `sum_omega p_omega = 1`.

## 5. Constraints

- **C1** (flight operation/cancellation): `sum_k x_ik + y_i = 1` for all i.
- **C2** (compatibility): `x_ik <= A_ik` for all i,k.
- **C3** (sequencing, incoming): `u_ik + sum_{j:(j,i) in A_k} z_jik = x_ik`.
- **C4** (sequencing, outgoing): `v_ik + sum_{j:(i,j) in A_k} z_ijk = x_ik`.
- **C5** (one start/end per aircraft): `sum_i u_ik <= 1`, `sum_i v_ik <= 1`.
- **C6** (initial location): `g_ik = 1` iff `origin(i) = P_k`; constraint
  `u_ik <= g_ik`.
- **C7** (initial availability):
  `S_i^dep + d_i,omega >= O_k + R_ik^start - M_ik^start * (1 - u_ik)`,
  for all i,k,omega.
- **C8** (turnaround/delay propagation):
  `d_j,omega >= d_i,omega + S_i^arr + R_ijk - S_j^dep - M_{i,j,k,omega} * (1 - z_ijk)`,
  for all feasible arcs and retained `omega in Omega^+`.
- **C9** (soft delay bound):
  `0 <= d_i,omega <= L_i * (1 - y_i) + e_i,omega`, `e_i,omega >= 0`.
- **C9b** (objective-derived bound, Big-M only -- see Section 6):
  `d_i,omega <= D_{i,omega}^max` for all `i` and retained `omega in Omega^+`.
  This is NOT a modeling preference, NOT an arbitrary operational cap, and
  distinct from the soft `L_i`. It is derived from the all-cancelled
  feasible incumbent so that `d_i,omega` has a finite, scenario-specific
  upper bound for valid Big-M construction without restricting any optimal
  solution.
- **C10** (initial disruption): `d_i,omega >= b_i,omega * (1 - y_i)`.
- **C11** (variable domains): `x_ik, y_i, z_ijk, u_ik, v_ik in {0,1}`;
  `d_i,omega, e_i,omega >= 0`.

Because cancellation (`y_i`) is unrestricted and first-stage, the model
remains feasible even when `b_i,omega > L_i` in a tail scenario -- the
solver can always cancel that flight. Whether it is cheaper to cancel
across all scenarios or pay the excess-delay penalty in the rare scenario
is exactly what the objective trades off; this is intended two-stage
behavior, not a feasibility bug.

## 6. Big-M values (corrected for the soft-threshold formulation)

**Why the original M_ijk is invalid under C9:** `M_ijk` must be large
enough to make the turnaround constraint (C8) automatically satisfied
whenever `z_ijk=0`, which requires
`M_ijk >= max(d_i,omega) + S_i^arr + R_ijk - S_j^dep - min(d_j,omega)`.
The original derivation used `max(d_i,omega) = L_i`, which was valid only
when L_i was a hard cap. Under the soft-threshold formulation (C9), `d_i,
omega` is bounded above by `L_i*(1-y_i) + e_i,omega`, and `e_i,omega` is
unbounded above -- so `L_i` is no longer a valid upper bound on `d_i,
omega`, and the original `M_ijk` formula is invalid (too small, which
could make the constraint bind even when `z_ijk=0`, silently cutting off
feasible solutions).

**Indicator constraints were investigated as an alternative** (per
Milestone 1 review) and ruled out for this implementation: PuLP's entire
constraint API is the general linear form `LpConstraint`
(`a1x1+...+anxn <=/=/>= b`), with no indicator-constraint primitive
exposed anywhere in its documentation or source, and CBC is not reachable
through PuLP in a way that exposes one either. Indicator constraints are
a feature of solvers such as CPLEX (via dedicated branching), not
something the intended PuLP/CBC stack supports. Big-M therefore remains
required.

**Removal of the midnight planning-horizon bound:** an earlier draft
derived `D_max_i` from midnight UTC of the day after the operating date,
imposing an artificial end-of-operating-day departure restriction. That
midnight-derived cap has been removed and replaced by an objective-derived
bound with no arbitrary operational delay cap.

**Fix (objective-derived bounds from the all-cancelled incumbent):**
Consider the all-flights-cancelled solution:
`y_i = 1` for all `i`, `x_ik = z_ijk = u_ik = v_ik = 0`, and
`d_i,omega = e_i,omega = 0` for all `i, omega`.
This solution is **always feasible** for every constraint C1--C11:
- C1: `0 + 1 = 1` for every flight `i`.
- C2--C6: `0 <= A_ik`, `0 + 0 = 0`, `0 <= 1`, `0 <= g_ik`.
- C7: `S_i^dep + 0 >= O_k + R_ik^start - M_ik^start * 1`, satisfied by
  definition of `M_ik^start = max(0, O_k + R_ik^start - S_i^dep)`.
- C8: `0 >= 0 + S_i^arr + R_ijk - S_j^dep - M_{i,j,k,omega} * 1`,
  satisfied by definition of `M_{i,j,k,omega}` (since `D_{i,omega}^max > 0`).
- C9: `0 <= L_i * (1 - 1) + 0 = 0`, `e_i,omega = 0 >= 0`.
- C10: `0 >= b_i,omega * (1 - 1) = 0`.
- C11: binary and non-negative variable domains are satisfied.

Because retained scenario probabilities sum to 1 (`sum_{omega in Omega^+} p_omega = 1`),
the objective value of this feasible incumbent is:

    U = sum_i C_i^can

For the current 16-flight synthetic network (`C_i^can = $600/flight`),
`U = 16 * $600 = $9,600` (computed dynamically from `C_i^can`, not hardcoded).

**Derivation of `D_{i,omega}^max`:**
Under the required non-negativity and positivity assumptions:
- all objective coefficients are strictly positive (`p_omega > 0` for
  retained `omega in Omega^+`, `C_i^can > 0`, `C_i^delay > 0`, `C^penalty > 0`), and
- all decision terms are non-negative (`y_i in {0,1}`, `d_i,omega >= 0`, `e_i,omega >= 0`).

Therefore every term in the objective is non-negative, and any optimal
solution `(x*, y*, z*, u*, v*, d*, e*)` must satisfy `Z* <= U`. In
particular, for every flight `i` and every retained scenario `omega in Omega^+`:

    p_omega * C_i^delay * d_i,omega <= Z* <= U
    ==> D_{i,omega}^max = U / (p_omega * C_i^delay)

**Optimal solution preservation vs. higher-cost feasible solutions:**
`d_i,omega <= D_{i,omega}^max` preserves **at least one optimal solution**
(in fact, every optimal solution, since no optimal solution can exceed
objective `U`). It **does not** preserve every higher-cost feasible
solution: feasible schedules whose objective exceeds `U` because of an
extreme delay `d_i,omega > D_{i,omega}^max` are excluded, which is
mathematically safe for minimization because cancelling all flights already
achieves strictly lower cost `U`.

**Zero-probability scenario exclusion and probability validation:**
If `p_omega = 0`, dividing by `p_omega` is undefined and that scenario
contributes zero weight to the expected objective. Accordingly:
- Negative probabilities (`p_omega < 0`) are rejected.
- Zero-probability scenarios (`p_omega = 0`) are excluded from
  optimization, forming the retained set `Omega^+ = {omega in Omega : p_omega > 0}`.
- An empty retained scenario set is rejected.
- Retained probabilities must sum to `1.0` within a documented numerical
  tolerance (`1e-6`), with **no silent renormalization** and **no artificial
  probability floors**.
- `C_i^delay > 0` is verified for every flight.

**Scenario-specific Big-M formulas:**

    U              = sum_i C_i^can
    D_{i,omega}^max = U / (p_omega * C_i^delay)     for all i, omega in Omega^+
    M_{i,j,k,omega} = max(0, D_{i,omega}^max + S_i^arr + R_ijk - S_j^dep)
    M_ik^start     = max(0, O_k + R_ik^start - S_i^dep)            [UNCHANGED]

`M_ik^start` is unaffected: its derivation only relies on `min(d_i,omega)
= 0` (a lower bound), never on `d_i,omega`'s upper bound, so the `D_{i,omega}^max`
derivation has no bearing on it.

## 7. ML integration

First stage (`x,y,z,u,v`) is common across scenarios; second stage
(`d_i,omega`, `e_i,omega`) is scenario-dependent. `b_i,omega` is supplied
by the existing `src/optimization/scenario_framework.py` (six scenarios:
`nominal`, `delay_p50/p75/p90/tail`, `cancellation_stress`) -- reused, not
duplicated. Per-flight outcome probabilities are currently averaged into
one network-wide weight per scenario; this does not model correlation
between individual flights' disruptions (documented limitation, carried
from the existing scenario framework).

## 8. Milestone 1 — Input Data Preparation (implemented)

New, purely additive files (original `flights.csv` / `aircraft.csv`
untouched):

| File | New parameters |
|---|---|
| `data/synthetic/operations/milp_aircraft_params.csv` | `initial_availability_utc` (O_k), `prep_time_min` (R_ik^start) |
| `data/synthetic/operations/milp_flight_params.csv` | `required_aircraft_type`, `max_permitted_delay_min` (L_i, **soft**), `cancellation_cost_usd` (C_i^can), `delay_cost_per_min_usd` (C_i^delay) |
| `data/synthetic/operations/milp_model_params.json` | `excess_delay_penalty_per_min_usd` (C^penalty), `currency`, provenance note |
| `src/optimization/milp_inputs.py` | Assembly + validation of all of the above, plus A_ik, g_ik, scenario probability validation/filtering (`Omega^+`), objective-derived `U` and `D_{i,omega}^max`, and scenario-specific Big-M formula construction. Reuses `scenario_framework.build_network_scenarios` for b_i_omega -- does not duplicate it. |

### Approved Milestone 1 decisions encoded

1. **Compatibility A_ik**: type-based. `required_aircraft_type` per flight
   derived from its originally-assigned aircraft's type; `A_ik=1` iff
   `aircraft_type(k) == required_aircraft_type(i)`.
2. **Initial availability O_k**: midnight UTC on 2026-06-15 for every
   aircraft, with a flat 30-minute `prep_time_min` (R_ik^start).
3. **Soft delay threshold L_i**: 60 minutes, flat, for every flight.
4. **Costs (illustrative synthetic USD, NOT actual American Airlines costs)**:
   cancellation $600/flight; ordinary delay $1.20/min; excess-delay
   penalty $6.00/min.
   `validate_penalty_ordering` enforces only `C^penalty > C_i^delay`
   (both $/minute, dimensionally comparable). It deliberately does NOT
   compare `C_i^can` ($/flight) against either per-minute rate --
   dimensionally inconsistent, and whether cancelling is cheaper than
   operating a flight at a given delay is a property of the objective
   evaluated against that flight's actual expected delay in each
   scenario, not a parameter-level ordering constraint.
5. **No arbitrary hard delay limit** is added in v1 -- the current synthetic
   dataset contains no verified regulatory or operational limit to encode
   as one, and the previous midnight-derived end-of-day cap has been
   removed. (`D_{i,omega}^max`, introduced in Section 6, is an
   objective-derived Big-M device from the feasible all-cancelled
   incumbent, not an operational delay policy.)

### Validation implemented

Operating-date single-day check, UTC-awareness of every timestamp column,
missing-value checks on every new parameter table, aircraft/flight ID
coverage checks (no missing or unexpected IDs), aircraft-type validity,
positivity of every cost and threshold parameter, the approved relative
cost ordering, binary well-formedness of A_ik, "every flight has >=1
compatible aircraft" (surfaced loudly rather than silently falling out at
solve time), consistency of the original rotations' first-flight origins
with `aircraft.home_base` (the basis for g_ik / Constraint 6), and that
`extract_b_i_omega`'s six named scenarios and weights-sum-to-1 property
match what `scenario_framework.build_network_scenarios` already
guarantees (not re-derived here).

### Milestone 2 — Complete MILP v1.0 Model, CBC Solver & Validation (implemented)

- [src/optimization/milp_arcs.py](file:///Users/rksanjayaanand/Projects/AirRecover-AI/src/optimization/milp_arcs.py): `build_sequencing_arcs` constructs time-forward, airport-compatible sequencing arcs `(i, j, k)` without filtering on scheduled turnaround slack.
- [src/optimization/milp_model.py](file:///Users/rksanjayaanand/Projects/AirRecover-AI/src/optimization/milp_model.py):
  - `create_milp_variables`: creates binary `x, y, z, u, v` and continuous non-negative `d, e` bound to the PuLP `LpProblem`.
  - Modular constraint builders for C1–C10 and domain verification for C11 (`verify_variable_domains`).
  - `set_milp_objective`: builds the two-stage objective with first-stage cancellation costs (`sum_i C_i^can * y_i`) and scenario-weighted delay + excess-delay costs (`sum_omega p_omega * sum_i (C_i^delay * d_{i,omega} + C^penalty * e_{i,omega})`).
  - `build_milp_model`: assembles the complete PuLP minimization model.
  - `solve_milp_model`: invokes CBC (`COIN_CMD`) with configurable time limit and distinguishes `Optimal`, `Feasible` (time-limit incumbent), `Infeasible`, `Unbounded`, and `Error`.
  - `extract_and_validate_solution`: extracts per-flight recovery decisions and scenario delays, validates C1–C10 and objective consistency, and refuses to report a plan without a valid incumbent.

### Remaining limitations

- Cost figures remain illustrative synthetic USD placeholders (explicitly labeled as such in `milp_model_params.json`); they encode the approved *relative* structure only, not calibrated real-world American Airlines operating costs.
- Per-flight outcome probabilities are still averaged into network-wide scenario weights via `scenario_framework.py`, without modeling inter-flight disruption correlation.
- Scope is strictly aircraft recovery (assignment, cancellation, sequencing, and departure/excess delays); crew, passenger itineraries, maintenance, ferry flights, and airport curfews are not modeled in MILP v1.0.

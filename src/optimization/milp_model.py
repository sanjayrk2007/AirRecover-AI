from __future__ import annotations
import math
from collections.abc import Sequence
import pandas as pd
import pulp
from src.optimization.milp_arcs import build_sequencing_arcs
from src.optimization.milp_inputs import (
    MilpInputs,
    assemble_milp_inputs,
    compute_turnaround_big_m,
    load_flights,
    timestamps_to_minutes_from_operating_midnight,
)


def create_milp_variables(
    flights: pd.DataFrame,
    aircraft: pd.DataFrame,
    arcs: Sequence[tuple[str, str, str]],
    compatibility_matrix: pd.DataFrame,
    scenario_names: Sequence[str],
    problem: pulp.LpProblem | None = None,
) -> dict:
    """
    Create the decision variables for the AirRecover-AI MILP.

    Variables
    ---------
    x[i, k]       = 1 if aircraft k operates flight i
    y[i]          = 1 if flight i is cancelled
    z[i, j, k]    = 1 if flight j immediately follows flight i
                    on aircraft k
    u[i, k]       = 1 if flight i is the first flight of aircraft k
    v[i, k]       = 1 if flight i is the last flight of aircraft k
    d[i, omega]   = departure delay of flight i in scenario omega
    e[i, omega]   = excess delay above the preferred threshold

    Aircraft assignment, cancellation and sequencing decisions
    are shared across scenarios. Delay variables are
    scenario-dependent.
    """

    # ---------------------------------------------------------
    # 1. Validate input columns
    # ---------------------------------------------------------

    if "flight_id" not in flights.columns:
        raise ValueError("Flights DataFrame must contain flight_id.")

    if "aircraft_id" not in aircraft.columns:
        raise ValueError("Aircraft DataFrame must contain aircraft_id.")

    flight_ids = flights["flight_id"].tolist()
    aircraft_ids = aircraft["aircraft_id"].tolist()
    scenario_names = list(scenario_names)

    if not flight_ids:
        raise ValueError("No flights supplied.")

    if not aircraft_ids:
        raise ValueError("No aircraft supplied.")

    if flights["flight_id"].duplicated().any():
        raise ValueError("Duplicate flight IDs detected.")

    if aircraft["aircraft_id"].duplicated().any():
        raise ValueError("Duplicate aircraft IDs detected.")

    if len(scenario_names) == 0:
        raise ValueError("At least one scenario is required.")

    if len(set(scenario_names)) != len(scenario_names):
        raise ValueError("Duplicate scenario names detected.")

    # ---------------------------------------------------------
    # 2. Validate compatibility matrix
    # ---------------------------------------------------------

    if not isinstance(compatibility_matrix, pd.DataFrame):
        raise TypeError("compatibility_matrix must be a DataFrame.")

    if not set(flight_ids).issubset(compatibility_matrix.index):
        raise ValueError(
            "Compatibility matrix is missing one or more flights."
        )

    if not set(aircraft_ids).issubset(compatibility_matrix.columns):
        raise ValueError(
            "Compatibility matrix is missing one or more aircraft."
        )

    compatibility_matrix = compatibility_matrix.loc[
        flight_ids, aircraft_ids
    ]

    if compatibility_matrix.isna().any().any():
        raise ValueError("Compatibility matrix contains missing values.")

    if not compatibility_matrix.isin([0, 1]).all().all():
        raise ValueError(
            "Compatibility matrix must contain only 0 and 1."
        )

    compatible_pairs = [
        (i, k)
        for i in flight_ids
        for k in aircraft_ids
        if compatibility_matrix.loc[i, k] == 1
    ]

    flights_without_aircraft = [
        i
        for i in flight_ids
        if not any(pair[0] == i for pair in compatible_pairs)
    ]

    if flights_without_aircraft:
        raise ValueError(
            "Flights without a compatible aircraft: "
            f"{flights_without_aircraft}"
        )

    compatible_pair_set = set(compatible_pairs)

    # ---------------------------------------------------------
    # 3. Validate sequencing arcs
    # ---------------------------------------------------------

    arcs = list(arcs)

    if len(arcs) != len(set(arcs)):
        raise ValueError("Duplicate sequencing arcs detected.")

    flight_id_set = set(flight_ids)
    aircraft_id_set = set(aircraft_ids)

    for arc in arcs:
        if len(arc) != 3:
            raise ValueError(
                f"Invalid arc {arc}. Each arc must be (i, j, k)."
            )

        i, j, k = arc

        if i not in flight_id_set or j not in flight_id_set:
            raise ValueError(f"Arc references an unknown flight: {arc}")

        if k not in aircraft_id_set:
            raise ValueError(f"Arc references an unknown aircraft: {arc}")

        if i == j:
            raise ValueError(f"Self-sequencing arc is invalid: {arc}")

        if (i, k) not in compatible_pair_set:
            raise ValueError(
                f"Aircraft {k} is incompatible with flight {i}."
            )

        if (j, k) not in compatible_pair_set:
            raise ValueError(
                f"Aircraft {k} is incompatible with flight {j}."
            )

    # ---------------------------------------------------------
    # 4. Create first-stage decision variables
    # ---------------------------------------------------------

    if problem is None:
        problem = pulp.LpProblem("AirRecover_MILP", pulp.LpMinimize)

    # Aircraft assignment: x[i, k]
    x = {
        (i, k): problem.add_variable(
            f"assign_{i}_{k}",
            cat=pulp.LpBinary,
        )
        for i, k in compatible_pairs
    }

    # Flight cancellation: y[i]
    y = {
        i: problem.add_variable(
            f"cancel_{i}",
            cat=pulp.LpBinary,
        )
        for i in flight_ids
    }

    # Immediate sequencing: z[i, j, k]
    z = {
        (i, j, k): problem.add_variable(
            f"sequence_{i}_{j}_{k}",
            cat=pulp.LpBinary,
        )
        for i, j, k in arcs
    }

    # First flight: u[i, k]
    u = {
        (i, k): problem.add_variable(
            f"first_{i}_{k}",
            cat=pulp.LpBinary,
        )
        for i, k in compatible_pairs
    }

    # Last flight: v[i, k]
    v = {
        (i, k): problem.add_variable(
            f"last_{i}_{k}",
            cat=pulp.LpBinary,
        )
        for i, k in compatible_pairs
    }

    # ---------------------------------------------------------
    # 5. Create scenario-dependent variables
    # ---------------------------------------------------------

    flight_scenario_pairs = [
        (i, omega)
        for i in flight_ids
        for omega in scenario_names
    ]

    # Departure delay: d[i, omega]
    d = {
        (i, omega): problem.add_variable(
            f"delay_{i}_{omega}",
            lowBound=0,
            cat=pulp.LpContinuous,
        )
        for i, omega in flight_scenario_pairs
    }

    # Excess delay: e[i, omega]
    e = {
        (i, omega): problem.add_variable(
            f"excess_delay_{i}_{omega}",
            lowBound=0,
            cat=pulp.LpContinuous,
        )
        for i, omega in flight_scenario_pairs
    }

    # ---------------------------------------------------------
    # 6. Return all variables
    # ---------------------------------------------------------

    return {
        "problem": problem,
        "x": x,
        "y": y,
        "z": z,
        "u": u,
        "v": v,
        "d": d,
        "e": e,
        "compatible_pairs": compatible_pairs,
    }

def add_assignment_constraints(model, variables, compatible_pairs):
    x = variables["x"]
    y = variables["y"]

    flights = list(y.keys())

    for i in flights:
        compatible_aircraft = [
            k for flight_id, k in compatible_pairs
            if flight_id == i
        ]

        model += (
            pulp.lpSum(x[i, k] for k in compatible_aircraft) + y[i] == 1,
            f"assignment_or_cancellation_{i}",
        )

def add_incoming_sequencing_constraints(
    model,
    variables,
    compatible_pairs,
    arcs,
):
    x = variables["x"]
    z = variables["z"]
    u = variables["u"]

    for i, k in compatible_pairs:
        predecessors = [
            z[j, i, k]
            for j, destination, aircraft_id in arcs
            if destination == i and aircraft_id == k
        ]

        model += (
            u[i, k] + pulp.lpSum(predecessors) == x[i, k],
            f"incoming_sequence_{i}_{k}",
        )

def add_outgoing_sequencing_constraints(
    model,
    variables,
    compatible_pairs,
    arcs,
):
    x = variables["x"]
    z = variables["z"]
    v = variables["v"]

    for i, k in compatible_pairs:
        successors = [
            z[i, j, aircraft_id]
            for origin, j, aircraft_id in arcs
            if origin == i and aircraft_id == k
        ]

        model += (
            v[i, k] + pulp.lpSum(successors) == x[i, k],
            f"outgoing_sequence_{i}_{k}",
        )

def add_first_last_constraints(model, variables, compatible_pairs):
    u = variables["u"]
    v = variables["v"]

    aircraft_ids = sorted({
        k for i, k in compatible_pairs
    })

    for k in aircraft_ids:
        compatible_flights = [
            i for i, aircraft_id in compatible_pairs
            if aircraft_id == k
        ]

        model += (
            pulp.lpSum(u[i, k] for i in compatible_flights) <= 1,
            f"at_most_one_first_{k}",
        )

        model += (
            pulp.lpSum(v[i, k] for i in compatible_flights) <= 1,
            f"at_most_one_last_{k}",
        )

def add_initial_location_constraints(
    model,
    variables,
    compatible_pairs,
    initial_location_indicator,
):
    u = variables["u"]

    for i, k in compatible_pairs:
        g_ik = initial_location_indicator.loc[i, k]

        model += (
            u[i, k] <= g_ik,
            f"initial_location_{i}_{k}",
        )

def add_initial_availability_constraints(
    model,
    variables,
    inputs,
):
    u = variables["u"]
    d = variables["d"]

    ref_midnight_utc = inputs.flights["scheduled_departure_utc"].dt.normalize().iloc[0]
    dep_min = pd.Series(
        timestamps_to_minutes_from_operating_midnight(
            inputs.flights["scheduled_departure_utc"],
            reference_midnight_utc=ref_midnight_utc,
        ).values,
        index=inputs.flights["flight_id"],
    )
    avail_min = pd.Series(
        timestamps_to_minutes_from_operating_midnight(
            inputs.aircraft_params["initial_availability_utc"],
            reference_midnight_utc=ref_midnight_utc,
        ).values,
        index=inputs.aircraft_params["aircraft_id"],
    )
    prep_min = inputs.aircraft_params.set_index("aircraft_id")["prep_time_min"]
    big_m = inputs.initial_availability_big_m

    for i, k in u:
        scheduled_departure = float(dep_min.loc[i])
        availability = float(avail_min.loc[k])
        preparation = float(prep_min.loc[k])
        M = float(big_m.loc[i, k])

        for omega in inputs.scenario_weights:
            model += (
                scheduled_departure + d[i, omega]
                >= availability + preparation - M * (1 - u[i, k]),
                f"initial_availability_{i}_{k}_{omega}",
            )


def add_delay_propagation_constraints(
    model,
    variables,
    arcs,
    inputs,
):
    """C8: Scenario-specific turnaround delay propagation."""
    z = variables["z"]
    d = variables["d"]

    ref_midnight_utc = inputs.flights["scheduled_departure_utc"].dt.normalize().iloc[0]
    arr_min = pd.Series(
        timestamps_to_minutes_from_operating_midnight(
            inputs.flights["scheduled_arrival_utc"],
            reference_midnight_utc=ref_midnight_utc,
        ).values,
        index=inputs.flights["flight_id"],
    )
    dep_min = pd.Series(
        timestamps_to_minutes_from_operating_midnight(
            inputs.flights["scheduled_departure_utc"],
            reference_midnight_utc=ref_midnight_utc,
        ).values,
        index=inputs.flights["flight_id"],
    )
    turnaround_min = inputs.aircraft.set_index("aircraft_id")["min_turnaround_min"]
    d_max_df = inputs.delay_upper_bound_min

    for i, j, k in arcs:
        s_i_arr = float(arr_min.loc[i])
        s_j_dep = float(dep_min.loc[j])
        r_ijk = float(turnaround_min.loc[k])

        for omega in inputs.scenario_weights:
            d_max_iw = float(d_max_df.loc[i, omega])
            if not math.isfinite(d_max_iw) or d_max_iw <= 0.0:
                raise ValueError(
                    f"Invalid delay upper bound D_max for ({i}, {omega}): {d_max_iw!r}."
                )
            big_m = compute_turnaround_big_m(s_i_arr, s_j_dep, r_ijk, d_max_iw)
            if not math.isfinite(big_m) or big_m < 0.0:
                raise ValueError(
                    f"Invalid turnaround Big-M for ({i}, {j}, {k}, {omega}): {big_m!r}."
                )

            model += (
                d[j, omega]
                >= d[i, omega]
                + s_i_arr
                + r_ijk
                - s_j_dep
                - big_m * (1 - z[i, j, k]),
                f"delay_propagation_{i}_{j}_{k}_{omega}",
            )


def add_soft_delay_threshold_constraints(model, variables, inputs):
    """C9: Soft preferred-delay threshold d[i, omega] <= L[i]*(1 - y[i]) + e[i, omega]."""
    y = variables["y"]
    d = variables["d"]
    e = variables["e"]
    thresholds = inputs.flight_params.set_index("flight_id")["max_permitted_delay_min"]

    for i in y:
        l_i = float(thresholds.loc[i])
        for omega in inputs.scenario_weights:
            model += (
                d[i, omega] <= l_i * (1 - y[i]) + e[i, omega],
                f"soft_delay_threshold_{i}_{omega}",
            )


def add_initial_disruption_constraints(model, variables, inputs):
    """C10: Scenario-specific initial disruption d[i, omega] >= b[i, omega]*(1 - y[i])."""
    y = variables["y"]
    d = variables["d"]
    b_df = inputs.b_i_omega

    for i in y:
        for omega in inputs.scenario_weights:
            b_iw = float(b_df.loc[i, omega])
            model += (
                d[i, omega] >= b_iw * (1 - y[i]),
                f"initial_disruption_{i}_{omega}",
            )


def verify_variable_domains(variables: dict) -> None:
    """C11: Verify binary and non-negative continuous variable domains."""
    for name in ("x", "y", "z", "u", "v"):
        for key, var in variables[name].items():
            if var.cat != "Integer" or var.lowBound != 0 or var.upBound != 1:
                raise ValueError(
                    f"Variable {name}[{key}] must be binary (Integer in [0, 1]), "
                    f"got cat={var.cat!r}, lb={var.lowBound!r}, ub={var.upBound!r}."
                )

    for name in ("d", "e"):
        for key, var in variables[name].items():
            if var.cat != "Continuous" or var.lowBound is None or var.lowBound < 0:
                raise ValueError(
                    f"Variable {name}[{key}] must be Continuous with lowBound >= 0, "
                    f"got cat={var.cat!r}, lb={var.lowBound!r}."
                )


def set_milp_objective(model: pulp.LpProblem, variables: dict, inputs: MilpInputs) -> None:
    """Set the two-stage expected disruption cost objective in illustrative USD."""
    y = variables["y"]
    d = variables["d"]
    e = variables["e"]

    fp = inputs.flight_params.set_index("flight_id")
    c_cancel = fp["cancellation_cost_usd"]
    c_delay = fp["delay_cost_per_min_usd"]
    c_excess = float(inputs.model_params["excess_delay_penalty_per_min_usd"])

    cancellation_cost = pulp.lpSum(float(c_cancel.loc[i]) * y[i] for i in y)
    expected_delay_cost = pulp.lpSum(
        float(p_omega) * (float(c_delay.loc[i]) * d[i, omega] + c_excess * e[i, omega])
        for omega, p_omega in inputs.scenario_weights.items()
        for i in y
    )
    model += cancellation_cost + expected_delay_cost


def build_milp_model(
    inputs: MilpInputs,
    arcs: Sequence[tuple[str, str, str]] | None = None,
    name: str = "AirRecover_MILP_v1",
) -> tuple[pulp.LpProblem, dict]:
    """Build the complete MILP v1.0 model (variables, C1-C11, and objective)."""
    if arcs is None:
        arcs = build_sequencing_arcs(inputs.flights, inputs.aircraft)

    model = pulp.LpProblem(name, pulp.LpMinimize)
    scenario_names = list(inputs.scenario_weights)

    variables = create_milp_variables(
        flights=inputs.flights,
        aircraft=inputs.aircraft,
        arcs=arcs,
        compatibility_matrix=inputs.compatibility_matrix,
        scenario_names=scenario_names,
        problem=model,
    )
    compatible_pairs = variables["compatible_pairs"]

    add_assignment_constraints(model, variables, compatible_pairs)
    add_incoming_sequencing_constraints(model, variables, compatible_pairs, arcs)
    add_outgoing_sequencing_constraints(model, variables, compatible_pairs, arcs)
    add_first_last_constraints(model, variables, compatible_pairs)
    add_initial_location_constraints(model, variables, compatible_pairs, inputs.initial_location_indicator)
    add_initial_availability_constraints(model, variables, inputs)
    add_delay_propagation_constraints(model, variables, arcs, inputs)
    add_soft_delay_threshold_constraints(model, variables, inputs)
    add_initial_disruption_constraints(model, variables, inputs)
    verify_variable_domains(variables)
    set_milp_objective(model, variables, inputs)

    return model, variables


def solve_milp_model(
    model: pulp.LpProblem,
    time_limit_sec: float | None = 60.0,
    msg: bool = False,
) -> dict:
    """Solve the MILP model using CBC (COIN_CMD) and classify solver outcome."""
    # CBC development builds can take the gap exit when roundoff makes
    # the reported gap slightly negative, even with both limits at zero.
    # A negative cutoff increment disables that exit and lets search finish.
    solver_kwargs: dict = {
        "msg": msg, "gapRel": 0.0, "gapAbs": 0.0,
        "options": [
            "increment -1e-10",
            # Keep CBC's row feasibility tighter for the scaled Big-M
            # constraints. The independent validator keeps its own tolerance.
            "primalTolerance 1e-9",
        ],
    }
    if time_limit_sec is not None:
        solver_kwargs["timeLimit"] = float(time_limit_sec)

    solver = pulp.getSolver("COIN_CMD", **solver_kwargs)
    if not solver.available():
        raise RuntimeError("CBC solver (COIN_CMD) is not available in this environment.")

    stats = model.solve(solver)
    raw_status = stats.status
    has_solution = bool(stats.has_solution)

    if raw_status == pulp.LpSolveStatus.Optimal:
        status_label = "Optimal"
    elif raw_status == pulp.LpSolveStatus.Infeasible:
        status_label = "Infeasible"
    elif raw_status == pulp.LpSolveStatus.Unbounded:
        status_label = "Unbounded"
    elif has_solution:
        status_label = "Feasible"
    else:
        status_label = "Error"

    return {
        "status": status_label,
        "has_solution": has_solution,
        "objective_usd": float(stats.objective) if has_solution and stats.objective is not None else None,
        "solve_time_sec": float(stats.time) if stats.time is not None else None,
        "raw_stats": stats,
    }


def extract_and_validate_solution(
    model: pulp.LpProblem,
    variables: dict,
    inputs: MilpInputs,
    arcs: Sequence[tuple[str, str, str]],
    solve_result: dict,
    tol: float = 1e-4,
) -> dict:
    """Extract a structured recovery plan from a valid incumbent and validate C1-C10."""
    if not solve_result.get("has_solution"):
        raise ValueError(
            f"Cannot extract recovery plan without a valid incumbent (status={solve_result.get('status')!r})."
        )

    x = variables["x"]
    y = variables["y"]
    z = variables["z"]
    u = variables["u"]
    v = variables["v"]
    d = variables["d"]
    e = variables["e"]
    compatible_pairs = variables["compatible_pairs"]

    x_val = {k: float(var.value() or 0.0) for k, var in x.items()}
    y_val = {k: float(var.value() or 0.0) for k, var in y.items()}
    z_val = {k: float(var.value() or 0.0) for k, var in z.items()}
    u_val = {k: float(var.value() or 0.0) for k, var in u.items()}
    v_val = {k: float(var.value() or 0.0) for k, var in v.items()}
    d_val = {k: float(var.value() or 0.0) for k, var in d.items()}
    e_val = {k: float(var.value() or 0.0) for k, var in e.items()}

    # Validate C1 & C2
    compat_mat = inputs.compatibility_matrix
    for fid in y:
        assigned = [k for (f, k) in compatible_pairs if f == fid and x_val[f, k] > 0.5]
        if abs(sum(x_val[fid, k] for (f, k) in compatible_pairs if f == fid) + y_val[fid] - 1.0) > tol:
            raise ValueError(f"C1 violated for flight {fid}.")
        for k in assigned:
            if compat_mat.loc[fid, k] != 1:
                raise ValueError(f"C2 violated for ({fid}, {k}).")

    # Validate C3 & C4
    for fid, k in compatible_pairs:
        in_sum = sum(z_val[j, fid, ac] for (j, dest, ac) in arcs if dest == fid and ac == k)
        out_sum = sum(z_val[fid, j, ac] for (orig, j, ac) in arcs if orig == fid and ac == k)
        if abs(u_val[fid, k] + in_sum - x_val[fid, k]) > tol:
            raise ValueError(f"C3 violated for ({fid}, {k}).")
        if abs(v_val[fid, k] + out_sum - x_val[fid, k]) > tol:
            raise ValueError(f"C4 violated for ({fid}, {k}).")

    # Validate C5 & C6
    g_ik = inputs.initial_location_indicator
    for ac in inputs.aircraft["aircraft_id"]:
        ac_flights = [fid for (fid, k) in compatible_pairs if k == ac]
        if sum(u_val[fid, ac] for fid in ac_flights) > 1.0 + tol:
            raise ValueError(f"C5 (first) violated for aircraft {ac}.")
        if sum(v_val[fid, ac] for fid in ac_flights) > 1.0 + tol:
            raise ValueError(f"C5 (last) violated for aircraft {ac}.")
        for fid in ac_flights:
            if u_val[fid, ac] > float(g_ik.loc[fid, ac]) + tol:
                raise ValueError(f"C6 violated for ({fid}, {ac}).")

    # Validate C7, C8, C9, C10
    ref_midnight_utc = inputs.flights["scheduled_departure_utc"].dt.normalize().iloc[0]
    dep_min = pd.Series(
        timestamps_to_minutes_from_operating_midnight(
            inputs.flights["scheduled_departure_utc"], reference_midnight_utc=ref_midnight_utc
        ).values,
        index=inputs.flights["flight_id"],
    )
    arr_min = pd.Series(
        timestamps_to_minutes_from_operating_midnight(
            inputs.flights["scheduled_arrival_utc"], reference_midnight_utc=ref_midnight_utc
        ).values,
        index=inputs.flights["flight_id"],
    )
    avail_min = pd.Series(
        timestamps_to_minutes_from_operating_midnight(
            inputs.aircraft_params["initial_availability_utc"], reference_midnight_utc=ref_midnight_utc
        ).values,
        index=inputs.aircraft_params["aircraft_id"],
    )
    prep_min = inputs.aircraft_params.set_index("aircraft_id")["prep_time_min"]
    turnaround_min = inputs.aircraft.set_index("aircraft_id")["min_turnaround_min"]
    thresholds = inputs.flight_params.set_index("flight_id")["max_permitted_delay_min"]

    for omega in inputs.scenario_weights:
        for fid, k in compatible_pairs:
            m_start = float(inputs.initial_availability_big_m.loc[fid, k])
            lhs = float(dep_min.loc[fid]) + d_val[fid, omega]
            rhs = float(avail_min.loc[k]) + float(prep_min.loc[k]) - m_start * (1.0 - u_val[fid, k])
            if lhs + tol < rhs:
                raise ValueError(f"C7 violated for ({fid}, {k}, {omega}).")

        for i, j, k in arcs:
            if z_val[i, j, k] > 0.5:
                if (
                    d_val[j, omega] + tol
                    < d_val[i, omega] + float(arr_min.loc[i]) + float(turnaround_min.loc[k]) - float(dep_min.loc[j])
                ):
                    raise ValueError(f"C8 violated for ({i}, {j}, {k}, {omega}).")

        for fid in y:
            if d_val[fid, omega] > float(thresholds.loc[fid]) * (1.0 - y_val[fid]) + e_val[fid, omega] + tol:
                raise ValueError(f"C9 violated for ({fid}, {omega}).")
            if d_val[fid, omega] + tol < float(inputs.b_i_omega.loc[fid, omega]) * (1.0 - y_val[fid]):
                raise ValueError(f"C10 violated for ({fid}, {omega}).")

    # Build structured recovery plan
    fp = inputs.flight_params.set_index("flight_id")
    c_cancel = fp["cancellation_cost_usd"]
    c_delay = fp["delay_cost_per_min_usd"]
    c_excess = float(inputs.model_params["excess_delay_penalty_per_min_usd"])

    rows = []
    reassigned_count = 0
    for row in inputs.flights.itertuples(index=False):
        fid = row.flight_id
        orig_ac = row.aircraft_id
        cancelled = y_val[fid] > 0.5
        assigned_ac = None
        is_first = False
        is_last = False
        if not cancelled:
            assigned_ac = next(k for (f, k) in compatible_pairs if f == fid and x_val[f, k] > 0.5)
            if assigned_ac != orig_ac:
                reassigned_count += 1
            is_first = u_val[fid, assigned_ac] > 0.5
            is_last = v_val[fid, assigned_ac] > 0.5

        rec = {
            "flight_id": fid,
            "original_aircraft": orig_ac,
            "assigned_aircraft": assigned_ac,
            "cancelled": cancelled,
            "is_first": is_first,
            "is_last": is_last,
        }
        for omega in inputs.scenario_weights:
            rec[f"delay_{omega}_min"] = round(d_val[fid, omega], 4)
            rec[f"excess_delay_{omega}_min"] = round(e_val[fid, omega], 4)
        rows.append(rec)

    plan_df = pd.DataFrame(rows)
    cancellation_cost_usd = sum(float(c_cancel.loc[fid]) * y_val[fid] for fid in y)
    expected_delay_cost_usd = sum(
        float(p_omega) * float(c_delay.loc[fid]) * d_val[fid, omega]
        for omega, p_omega in inputs.scenario_weights.items()
        for fid in y
    )
    expected_excess_penalty_usd = sum(
        float(p_omega) * c_excess * e_val[fid, omega]
        for omega, p_omega in inputs.scenario_weights.items()
        for fid in y
    )
    total_obj = cancellation_cost_usd + expected_delay_cost_usd + expected_excess_penalty_usd

    if solve_result.get("objective_usd") is not None:
        if abs(total_obj - float(solve_result["objective_usd"])) > max(tol, 1e-2):
            raise ValueError(
                f"Extracted objective {total_obj:.4f} does not match solver objective "
                f"{solve_result['objective_usd']:.4f}."
            )

    cancelled_flights = int(plan_df["cancelled"].sum())
    operated_flights = len(plan_df) - cancelled_flights

    return {
        "solver_status": solve_result["status"],
        "objective_usd": total_obj,
        "operated_flights": operated_flights,
        "cancelled_flights": cancelled_flights,
        "reassigned_flights": reassigned_count,
        "cancellation_cost_usd": cancellation_cost_usd,
        "expected_delay_cost_usd": expected_delay_cost_usd,
        "expected_excess_penalty_usd": expected_excess_penalty_usd,
        "recovery_plan": plan_df,
    }


def run_milp_demo() -> dict:
    """End-to-end MILP v1.0 demonstration on the synthetic 16-flight network."""
    flights = load_flights()
    ml_predictions = pd.DataFrame({
        "flight_id": flights["flight_id"],
        "delay_probability": 0.30,          # ILLUSTRATIVE placeholder, not a real model prediction
        "cancellation_probability": 0.02,  # ILLUSTRATIVE placeholder, not a real model prediction
    })
    inputs = assemble_milp_inputs(ml_predictions)
    arcs = build_sequencing_arcs(inputs.flights, inputs.aircraft)
    model, variables = build_milp_model(inputs, arcs=arcs)
    solve_result = solve_milp_model(model, time_limit_sec=60.0, msg=False)
    summary = extract_and_validate_solution(model, variables, inputs, arcs, solve_result)

    print("=== MILP v1.0 END-TO-END RECOVERY DEMONSTRATION ===")
    print("(Costs are illustrative synthetic USD; ML predictions are illustrative placeholders)")
    print(f"Solver status:              {summary['solver_status']}")
    print(f"Objective (USD):            ${summary['objective_usd']:,.2f}")
    print(f"Operated flights:           {summary['operated_flights']}")
    print(f"Cancelled flights:          {summary['cancelled_flights']}")
    print(f"Aircraft reassigned:        {summary['reassigned_flights']}")
    print(f"Cancellation cost (USD):    ${summary['cancellation_cost_usd']:,.2f}")
    print(f"Expected delay cost (USD):  ${summary['expected_delay_cost_usd']:,.2f}")
    print(f"Expected excess pen (USD):  ${summary['expected_excess_penalty_usd']:,.2f}")
    return summary


if __name__ == "__main__":
    run_milp_demo()
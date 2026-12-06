import pandas as pd
import pulp
import pytest

from src.optimization.milp_arcs import build_sequencing_arcs
from src.optimization.milp_inputs import (
    assemble_milp_inputs,
    build_initial_availability_big_m_matrix,
    compute_initial_availability_big_m,
    load_flights,
    timestamps_to_minutes_from_operating_midnight,
)
from src.optimization.milp_model import (
    add_assignment_constraints,
    add_delay_propagation_constraints,
    add_first_last_constraints,
    add_incoming_sequencing_constraints,
    add_initial_availability_constraints,
    add_initial_disruption_constraints,
    add_initial_location_constraints,
    add_outgoing_sequencing_constraints,
    add_soft_delay_threshold_constraints,
    build_milp_model,
    create_milp_variables,
    extract_and_validate_solution,
    set_milp_objective,
    solve_milp_model,
    verify_variable_domains,
)


# =========================================================
# Shared fixtures
# =========================================================

@pytest.fixture
def model():
    return pulp.LpProblem(
        "MILP_Constraint_Test",
        pulp.LpMinimize,
    )


@pytest.fixture
def context(model):
    """
    Assemble the actual operational inputs with illustrative
    ML predictions covering every operational flight, and bind
    all MILP variables to the fresh `model` fixture.
    """
    flights = load_flights()

    # Synthetic probabilities for testing only.
    ml_predictions = pd.DataFrame({
        "flight_id": flights["flight_id"].tolist(),
        "delay_probability": 0.25,
        "cancellation_probability": 0.02,
    })

    inputs = assemble_milp_inputs(ml_predictions)

    arcs = build_sequencing_arcs(
        inputs.flights,
        inputs.aircraft,
    )

    scenario_names = list(inputs.scenario_weights)

    variables = create_milp_variables(
        flights=inputs.flights,
        aircraft=inputs.aircraft,
        arcs=arcs,
        compatibility_matrix=inputs.compatibility_matrix,
        scenario_names=scenario_names,
        problem=model,
    )

    return {
        "model": model,
        "inputs": inputs,
        "flights": inputs.flights,
        "aircraft": inputs.aircraft,
        "arcs": arcs,
        "variables": variables,
        "compatible_pairs": list(variables["x"].keys()),
    }


def _solve(model: pulp.LpProblem):
    return model.solve(pulp.getSolver("COIN_CMD", msg=False))


# =========================================================
# C1: Every flight is operated once or cancelled
# =========================================================

def test_c1_assignment_or_cancellation(context, model):
    variables = context["variables"]
    compatible_pairs = context["compatible_pairs"]

    add_assignment_constraints(
        model,
        variables,
        compatible_pairs,
    )

    assert len(model.constraints()) == len(variables["y"])

    # Behavioural check 1: cancelling F001 forces all compatible x[F001, k] = 0
    x = variables["x"]
    y = variables["y"]
    f001_aircraft = [k for f, k in compatible_pairs if f == "F001"]
    assert len(f001_aircraft) == 2

    model += y["F001"] == 1
    stats = _solve(model)
    assert stats.status == pulp.LpSolveStatus.Optimal
    for k in f001_aircraft:
        assert x["F001", k].value() == pytest.approx(0.0)


def test_c1_rejects_double_assignment_and_unassigned_flight(context, model):
    variables = context["variables"]
    compatible_pairs = context["compatible_pairs"]

    add_assignment_constraints(model, variables, compatible_pairs)
    x = variables["x"]
    y = variables["y"]
    f001_aircraft = [k for f, k in compatible_pairs if f == "F001"]

    # Double-assigning F001 must be infeasible
    model += x["F001", f001_aircraft[0]] == 1
    model += x["F001", f001_aircraft[1]] == 1
    stats = _solve(model)
    assert stats.status == pulp.LpSolveStatus.Infeasible


def test_c1_rejects_neither_operated_nor_cancelled(context, model):
    variables = context["variables"]
    compatible_pairs = context["compatible_pairs"]

    add_assignment_constraints(model, variables, compatible_pairs)
    x = variables["x"]
    y = variables["y"]
    f001_aircraft = [k for f, k in compatible_pairs if f == "F001"]

    model += y["F001"] == 0
    for k in f001_aircraft:
        model += x["F001", k] == 0
    stats = _solve(model)
    assert stats.status == pulp.LpSolveStatus.Infeasible


# =========================================================
# C2: Aircraft compatibility is enforced by construction
# =========================================================

def test_c2_incompatible_assignments_do_not_exist(context):
    compatibility = context["inputs"].compatibility_matrix
    variables = context["variables"]
    x = variables["x"]
    u = variables["u"]
    v = variables["v"]
    z = variables["z"]

    for flight_id in compatibility.index:
        for aircraft_id in compatibility.columns:
            if compatibility.loc[flight_id, aircraft_id] == 0:
                assert (flight_id, aircraft_id) not in x
                assert (flight_id, aircraft_id) not in u
                assert (flight_id, aircraft_id) not in v

    for flight_id, aircraft_id in x:
        assert compatibility.loc[flight_id, aircraft_id] == 1

    for i, j, k in z:
        assert compatibility.loc[i, k] == 1
        assert compatibility.loc[j, k] == 1


# =========================================================
# C3: Every assigned flight has one predecessor or is first
# =========================================================

def test_c3_incoming_sequencing(context, model):
    variables = context["variables"]
    compatible_pairs = context["compatible_pairs"]
    arcs = context["arcs"]

    add_incoming_sequencing_constraints(
        model,
        variables,
        compatible_pairs,
        arcs,
    )

    assert len(model.constraints()) == len(compatible_pairs)

    # Behavioural: pick an arc (i, j, k); if x[j, k] == 1 and u[j, k] == 1,
    # then all incoming z[i, j, k] must be 0; and u[j, k] == 1 + z[i, j, k] == 1 is infeasible.
    i, j, k = arcs[0]
    x = variables["x"]
    u = variables["u"]
    z = variables["z"]

    model += x[j, k] == 1
    model += u[j, k] == 1
    stats = _solve(model)
    assert stats.status == pulp.LpSolveStatus.Optimal
    assert z[i, j, k].value() == pytest.approx(0.0)

    # Simultaneously first and having a predecessor violates C3
    model += z[i, j, k] == 1
    stats_bad = _solve(model)
    assert stats_bad.status == pulp.LpSolveStatus.Infeasible


# =========================================================
# C4: Every assigned flight has one successor or is last
# =========================================================

def test_c4_outgoing_sequencing(context, model):
    variables = context["variables"]
    compatible_pairs = context["compatible_pairs"]
    arcs = context["arcs"]

    add_outgoing_sequencing_constraints(
        model,
        variables,
        compatible_pairs,
        arcs,
    )

    assert len(model.constraints()) == len(compatible_pairs)

    # Behavioural: pick an arc (i, j, k); if x[i, k] == 1 and v[i, k] == 1,
    # then outgoing z[i, j, k] must be 0; and v[i, k] == 1 + z[i, j, k] == 1 is infeasible.
    i, j, k = arcs[0]
    x = variables["x"]
    v = variables["v"]
    z = variables["z"]

    model += x[i, k] == 1
    model += v[i, k] == 1
    stats = _solve(model)
    assert stats.status == pulp.LpSolveStatus.Optimal
    assert z[i, j, k].value() == pytest.approx(0.0)

    # Simultaneously last and having a successor violates C4
    model += z[i, j, k] == 1
    stats_bad = _solve(model)
    assert stats_bad.status == pulp.LpSolveStatus.Infeasible


# =========================================================
# C5: At most one first and one last flight per aircraft
# =========================================================

def test_c5_at_most_one_first_and_last(context, model):
    variables = context["variables"]
    compatible_pairs = context["compatible_pairs"]

    add_first_last_constraints(
        model,
        variables,
        compatible_pairs,
    )

    aircraft_ids = {
        aircraft_id
        for _, aircraft_id in compatible_pairs
    }

    assert len(model.constraints()) == 2 * len(aircraft_ids)

    # Behavioural: for AC001, one first + one last is feasible; two firsts is infeasible.
    ac001_flights = [i for i, k in compatible_pairs if k == "AC001"]
    assert len(ac001_flights) >= 2
    u = variables["u"]
    v = variables["v"]

    model += u[ac001_flights[0], "AC001"] == 1
    model += v[ac001_flights[1], "AC001"] == 1
    stats_ok = _solve(model)
    assert stats_ok.status == pulp.LpSolveStatus.Optimal

    # Adding a second first flight on AC001 must be infeasible
    model += u[ac001_flights[1], "AC001"] == 1
    stats_bad = _solve(model)
    assert stats_bad.status == pulp.LpSolveStatus.Infeasible


def test_c5_rejects_two_last_flights(context, model):
    variables = context["variables"]
    compatible_pairs = context["compatible_pairs"]
    add_first_last_constraints(model, variables, compatible_pairs)

    ac001_flights = [i for i, k in compatible_pairs if k == "AC001"]
    v = variables["v"]
    model += v[ac001_flights[0], "AC001"] == 1
    model += v[ac001_flights[1], "AC001"] == 1
    stats_bad = _solve(model)
    assert stats_bad.status == pulp.LpSolveStatus.Infeasible


# =========================================================
# C6: First flight must originate at aircraft home base
# =========================================================

def test_c6_initial_location(context, model):
    inputs = context["inputs"]
    variables = context["variables"]
    compatible_pairs = context["compatible_pairs"]
    g = inputs.initial_location_indicator

    add_initial_location_constraints(
        model,
        variables,
        compatible_pairs,
        g,
    )

    assert len(model.constraints()) == len(compatible_pairs)

    # Behavioural: a flight originating at home base (g_ik == 1) can be first;
    # a flight not originating at home base (g_ik == 0) cannot be first.
    u = variables["u"]
    valid_pair = next((i, k) for i, k in compatible_pairs if g.loc[i, k] == 1)
    invalid_pair = next((i, k) for i, k in compatible_pairs if g.loc[i, k] == 0)

    model += u[valid_pair] == 1
    assert _solve(model).status == pulp.LpSolveStatus.Optimal

    model += u[invalid_pair] == 1
    assert _solve(model).status == pulp.LpSolveStatus.Infeasible


# =========================================================
# C7: Initial aircraft availability
# =========================================================

def test_c7_initial_availability(context, model):
    inputs = context["inputs"]
    variables = context["variables"]

    add_initial_availability_constraints(
        model,
        variables,
        inputs,
    )

    expected_constraints = (
        len(variables["u"])
        * len(inputs.scenario_weights)
    )

    assert len(model.constraints()) == expected_constraints


def test_c7_timestamp_to_minute_conversion(context):
    inputs = context["inputs"]
    ref_midnight = pd.Timestamp("2026-06-15 00:00:00", tz="UTC")
    dep_min = timestamps_to_minutes_from_operating_midnight(
        inputs.flights["scheduled_departure_utc"], reference_midnight_utc=ref_midnight
    )
    avail_min = timestamps_to_minutes_from_operating_midnight(
        inputs.aircraft_params["initial_availability_utc"], reference_midnight_utc=ref_midnight
    )
    assert (avail_min == 0.0).all()
    assert (dep_min >= 0.0).all()
    # First flight F001 departs at 08:00 UTC -> 480.0 min
    f001_idx = inputs.flights.index[inputs.flights["flight_id"] == "F001"][0]
    assert dep_min.loc[f001_idx] == pytest.approx(480.0)


def test_c7_big_m_matrix_indexing_and_prep_time_column(context):
    inputs = context["inputs"]
    m_df = inputs.initial_availability_big_m
    assert set(m_df.index) == set(inputs.flights["flight_id"])
    assert set(m_df.columns) == set(inputs.aircraft["aircraft_id"])
    assert "prep_time_min" in inputs.aircraft_params.columns
    assert (inputs.aircraft_params["prep_time_min"] == 30).all()
    # On the operational dataset, O_k=0, R=30, and S_i_dep >= 480 -> M_ik^start = 0.0
    assert (m_df.to_numpy() == 0.0).all()

    # With a late initial availability (e.g., 08:00 UTC = 480 min) and 30 min prep,
    # F001 (08:00 UTC = 480 min) must have M = max(0, 480 + 30 - 480) = 30.0
    late_ap = inputs.aircraft_params.copy()
    late_ap.loc[late_ap["aircraft_id"] == "AC001", "initial_availability_utc"] = pd.Timestamp(
        "2026-06-15 08:00:00", tz="UTC"
    )
    late_m = build_initial_availability_big_m_matrix(inputs.flights, late_ap)
    assert late_m.loc["F001", "AC001"] == pytest.approx(30.0)


def test_c7_feasibility_and_required_delay_and_deactivation(context, model):
    """
    Test C7 on the full MILP inputs with one aircraft (AC001) becoming
    available at 08:00 UTC (480 min) + 30 min prep = 510 min, while F001
    departs at 08:00 UTC (480 min) and AC003 is available at 00:00 UTC (0 min).
    """
    inputs = context["inputs"]
    variables = context["variables"]

    # Modify AC001 availability to 08:00 UTC (480 min) on a fresh copy of inputs
    inputs.aircraft_params.loc[
        inputs.aircraft_params["aircraft_id"] == "AC001", "initial_availability_utc"
    ] = pd.Timestamp("2026-06-15 08:00:00", tz="UTC")
    inputs.initial_availability_big_m = build_initial_availability_big_m_matrix(
        inputs.flights, inputs.aircraft_params
    )

    add_initial_availability_constraints(model, variables, inputs)

    u = variables["u"]
    d = variables["d"]
    scenarios = list(inputs.scenario_weights)

    # 1. If F001 is first on AC003 (available at 0+30=30 <= 360), d=0 is feasible
    model_on_time = pulp.LpProblem("C7_OnTime", pulp.LpMinimize)
    vars_ot = create_milp_variables(
        flights=inputs.flights,
        aircraft=inputs.aircraft,
        arcs=context["arcs"],
        compatibility_matrix=inputs.compatibility_matrix,
        scenario_names=scenarios,
        problem=model_on_time,
    )
    add_initial_availability_constraints(model_on_time, vars_ot, inputs)
    model_on_time += vars_ot["u"]["F001", "AC003"] == 1
    model_on_time += pulp.lpSum(vars_ot["d"]["F001", w] for w in scenarios)
    assert _solve(model_on_time).status == pulp.LpSolveStatus.Optimal
    for w in scenarios:
        assert vars_ot["d"]["F001", w].value() == pytest.approx(0.0)

    # 2. If F001 is first on AC001 (available at 480+30=510 > 480), required delay >= 30 in every scenario
    model_late = pulp.LpProblem("C7_Late", pulp.LpMinimize)
    vars_late = create_milp_variables(
        flights=inputs.flights,
        aircraft=inputs.aircraft,
        arcs=context["arcs"],
        compatibility_matrix=inputs.compatibility_matrix,
        scenario_names=scenarios,
        problem=model_late,
    )
    add_initial_availability_constraints(model_late, vars_late, inputs)
    model_late += vars_late["u"]["F001", "AC001"] == 1
    model_late += pulp.lpSum(vars_late["d"]["F001", w] for w in scenarios)
    assert _solve(model_late).status == pulp.LpSolveStatus.Optimal
    for w in scenarios:
        assert vars_late["d"]["F001", w].value() == pytest.approx(30.0)

    # Forcing delay < 30 when u[F001, AC001] == 1 must be infeasible
    model_late += vars_late["d"]["F001", scenarios[0]] <= 29.0
    assert _solve(model_late).status == pulp.LpSolveStatus.Infeasible

    # 3. When F001 is NOT first on AC001 (u[F001, AC001] == 0), Big-M deactivates C7 so d = 0 is feasible
    model_deact = pulp.LpProblem("C7_Deactivated", pulp.LpMinimize)
    vars_deact = create_milp_variables(
        flights=inputs.flights,
        aircraft=inputs.aircraft,
        arcs=context["arcs"],
        compatibility_matrix=inputs.compatibility_matrix,
        scenario_names=scenarios,
        problem=model_deact,
    )
    add_initial_availability_constraints(model_deact, vars_deact, inputs)
    model_deact += vars_deact["u"]["F001", "AC001"] == 0
    model_deact += pulp.lpSum(vars_deact["d"]["F001", w] for w in scenarios)
    assert _solve(model_deact).status == pulp.LpSolveStatus.Optimal
    for w in scenarios:
        assert vars_deact["d"]["F001", w].value() == pytest.approx(0.0)


def test_c7_big_m_expression_and_scenario_behaviour():
    """
    Verify the C7 Big-M formula and mathematical behaviour on a controlled
    minute-denominated instance across multiple scenarios:
      S_i^dep + d_{i,w} >= O_k + R_{ik}^{start} - M_{ik}^{start} * (1 - u_{ik})
    """
    o_k_min = 600.0
    r_ik_start_min = 30.0
    s_i_dep_min = 480.0
    m_ik_start = compute_initial_availability_big_m(o_k_min, r_ik_start_min, s_i_dep_min)
    assert m_ik_start == pytest.approx(150.0)

    scenarios = ["nominal", "delay_p50"]
    prob = pulp.LpProblem("C7_Controlled", pulp.LpMinimize)
    u = prob.add_variable("u_F1_AC1", cat=pulp.LpBinary)
    d = {w: prob.add_variable(f"d_F1_{w}", lowBound=0, cat=pulp.LpContinuous) for w in scenarios}

    for w in scenarios:
        prob += (
            s_i_dep_min + d[w] >= o_k_min + r_ik_start_min - m_ik_start * (1 - u),
            f"c7_{w}",
        )
    prob += pulp.lpSum(d[w] for w in scenarios)

    # When u = 1, constraint is active: d[w] >= 600 + 30 - 480 = 150 in every scenario
    prob += u == 1
    stats_active = _solve(prob)
    assert stats_active.status == pulp.LpSolveStatus.Optimal
    for w in scenarios:
        assert d[w].value() == pytest.approx(150.0)

    # When u = 0, Big-M deactivates the constraint so d[w] = 0 is feasible
    prob_inactive = pulp.LpProblem("C7_Controlled_Inactive", pulp.LpMinimize)
    u0 = prob_inactive.add_variable("u_F1_AC1", cat=pulp.LpBinary)
    d0 = {w: prob_inactive.add_variable(f"d_F1_{w}", lowBound=0, cat=pulp.LpContinuous) for w in scenarios}
    for w in scenarios:
        prob_inactive += (
            s_i_dep_min + d0[w] >= o_k_min + r_ik_start_min - m_ik_start * (1 - u0),
            f"c7_{w}",
        )
    prob_inactive += u0 == 0
    prob_inactive += pulp.lpSum(d0[w] for w in scenarios)
    stats_inactive = _solve(prob_inactive)
    assert stats_inactive.status == pulp.LpSolveStatus.Optimal
    for w in scenarios:
        assert d0[w].value() == pytest.approx(0.0)


# =========================================================
# C8: Delay propagation
# =========================================================

def test_c8_delay_propagation_selected_and_unselected_arc(context, model):
    inputs = context["inputs"]
    variables = context["variables"]
    arcs = context["arcs"]

    add_delay_propagation_constraints(model, variables, arcs, inputs)
    assert len(model.constraints()) == len(arcs) * len(inputs.scenario_weights)

    # Pick an arc (i, j, k) with a 60-min scheduled gap (e.g., F001 -> F002 on AC001:
    # F001 arr 10:30, F002 dep 11:30, gap=60, turnaround=45 => slack=15).
    i, j, k = ("F001", "F002", "AC001")
    assert (i, j, k) in arcs
    z = variables["z"]
    d = variables["d"]
    scenarios = list(inputs.scenario_weights)

    # Selected arc (z=1) with d[i, w] = 40 propagates: d[j, w] >= 40 + (45 - 60) = 25
    model += z[i, j, k] == 1
    for w in scenarios:
        model += d[i, w] == 40.0
    model += pulp.lpSum(d[j, w] for w in scenarios)
    assert _solve(model).status == pulp.LpSolveStatus.Optimal
    for w in scenarios:
        assert d[j, w].value() == pytest.approx(25.0)

    # Unselected arc (z=0) deactivates propagation so d[j, w] = 0 is feasible even when d[i, w] = 200
    m_off = pulp.LpProblem("C8_Unselected", pulp.LpMinimize)
    v_off = create_milp_variables(
        flights=inputs.flights,
        aircraft=inputs.aircraft,
        arcs=arcs,
        compatibility_matrix=inputs.compatibility_matrix,
        scenario_names=scenarios,
        problem=m_off,
    )
    add_delay_propagation_constraints(m_off, v_off, arcs, inputs)
    m_off += v_off["z"][i, j, k] == 0
    for w in scenarios:
        m_off += v_off["d"][i, w] == 200.0
    m_off += pulp.lpSum(v_off["d"][j, w] for w in scenarios)
    assert _solve(m_off).status == pulp.LpSolveStatus.Optimal
    for w in scenarios:
        assert v_off["d"][j, w].value() == pytest.approx(0.0)


def test_c8_uses_scenario_specific_big_m_and_rejects_invalid_big_m(context, model):
    inputs = context["inputs"]
    variables = context["variables"]
    arcs = context["arcs"]

    # Scenario-specific Big-M differs across scenarios with different weights
    d_max = inputs.delay_upper_bound_min
    assert d_max.loc["F001"].nunique() == len(inputs.scenario_weights)

    # Reject NaN / non-positive D_max
    inputs.delay_upper_bound_min.iloc[0, 0] = float("nan")
    with pytest.raises(ValueError, match="Invalid delay upper bound"):
        add_delay_propagation_constraints(model, variables, arcs, inputs)

    inputs.delay_upper_bound_min.iloc[0, 0] = -5.0
    with pytest.raises(ValueError, match="Invalid delay upper bound"):
        add_delay_propagation_constraints(model, variables, arcs, inputs)


# =========================================================
# C9: Soft preferred-delay threshold
# =========================================================

def test_c9_soft_delay_threshold_behaviour(context, model):
    inputs = context["inputs"]
    variables = context["variables"]
    add_soft_delay_threshold_constraints(model, variables, inputs)
    assert len(model.constraints()) == len(variables["y"]) * len(inputs.scenario_weights)

    y = variables["y"]
    d = variables["d"]
    e = variables["e"]
    w0 = next(iter(inputs.scenario_weights))

    # Delay <= 60 (e.g. 45 min) when operated (y=0) requires e = 0
    model += y["F001"] == 0
    model += d["F001", w0] == 45.0
    # Delay > 60 (e.g. 95 min) is STILL FEASIBLE (soft threshold) and requires e >= 35
    model += y["F002"] == 0
    model += d["F002", w0] == 95.0
    model += e["F001", w0] + e["F002", w0]
    assert _solve(model).status == pulp.LpSolveStatus.Optimal
    assert e["F001", w0].value() == pytest.approx(0.0)
    assert e["F002", w0].value() == pytest.approx(35.0)


# =========================================================
# C10: Initial disruption
# =========================================================

def test_c10_initial_disruption_enforced_and_deactivated_on_cancel(context, model):
    inputs = context["inputs"]
    variables = context["variables"]
    add_initial_disruption_constraints(model, variables, inputs)
    assert len(model.constraints()) == len(variables["y"]) * len(inputs.scenario_weights)

    y = variables["y"]
    d = variables["d"]
    scenarios = list(inputs.scenario_weights)

    # F001 has initial_delay_minutes = 35 in nominal; operated (y=0) => d >= 35
    model += y["F001"] == 0
    # F009 has initial_delay_minutes = 55 in nominal; cancelled (y=1) => d = 0 feasible
    model += y["F009"] == 1
    model += pulp.lpSum(d["F001", w] + d["F009", w] for w in scenarios)
    assert _solve(model).status == pulp.LpSolveStatus.Optimal
    for w in scenarios:
        assert d["F001", w].value() == pytest.approx(float(inputs.b_i_omega.loc["F001", w]))
        assert d["F009", w].value() == pytest.approx(0.0)


# =========================================================
# C11: Variable domains
# =========================================================

def test_c11_variable_domains_verified(context):
    variables = context["variables"]
    verify_variable_domains(variables)

    for name in ("x", "y", "z", "u", "v"):
        for var in variables[name].values():
            assert var.cat == "Integer"
            assert var.lowBound == 0
            assert var.upBound == 1

    for name in ("d", "e"):
        for var in variables[name].values():
            assert var.cat == "Continuous"
            assert var.lowBound == 0


# =========================================================
# Objective & End-to-End CBC Solve / Extraction / Validation
# =========================================================

def test_objective_matches_manual_calculation(context, model):
    inputs = context["inputs"]
    variables = context["variables"]
    set_milp_objective(model, variables, inputs)

    y = variables["y"]
    d = variables["d"]
    e = variables["e"]
    scenarios = list(inputs.scenario_weights)
    w0 = scenarios[0]
    p0 = inputs.scenario_weights[w0]

    # Fix: cancel F001 (y=1, cost $600 once, NOT multiplied by p_omega),
    # operate F002 with d=10 in w0 (cost p0 * 1.20 * 10) and e=5 in w0 (cost p0 * 6.00 * 5).
    # All other y=0, d=0, e=0.
    for fid in y:
        model += y[fid] == (1 if fid == "F001" else 0)
        for w in scenarios:
            model += d[fid, w] == (10.0 if (fid == "F002" and w == w0) else 0.0)
            model += e[fid, w] == (5.0 if (fid == "F002" and w == w0) else 0.0)

    res = solve_milp_model(model)
    assert res["status"] == "Optimal"
    expected_obj = 600.0 + p0 * (1.20 * 10.0 + 6.00 * 5.0)
    assert res["objective_usd"] == pytest.approx(expected_obj)


def test_end_to_end_milp_solve_and_solution_validation():
    flights = load_flights()
    ml_predictions = pd.DataFrame({
        "flight_id": flights["flight_id"].tolist(),
        "delay_probability": 0.30,
        "cancellation_probability": 0.02,
    })
    inputs = assemble_milp_inputs(ml_predictions)
    arcs = build_sequencing_arcs(inputs.flights, inputs.aircraft)
    model, variables = build_milp_model(inputs, arcs=arcs)

    solve_res = solve_milp_model(model, time_limit_sec=60.0)
    assert solve_res["status"] == "Optimal"
    assert solve_res["has_solution"] is True

    summary = extract_and_validate_solution(model, variables, inputs, arcs, solve_res)
    assert summary["solver_status"] == "Optimal"
    assert summary["operated_flights"] + summary["cancelled_flights"] == len(flights)
    assert summary["objective_usd"] <= inputs.objective_upper_bound_usd
    assert summary["objective_usd"] == pytest.approx(
        summary["cancellation_cost_usd"]
        + summary["expected_delay_cost_usd"]
        + summary["expected_excess_penalty_usd"]
    )
    assert len(summary["recovery_plan"]) == len(flights)


def test_all_flights_cancelled_is_feasible_with_cost_u():
    flights = load_flights()
    ml_predictions = pd.DataFrame({
        "flight_id": flights["flight_id"].tolist(),
        "delay_probability": 0.30,
        "cancellation_probability": 0.02,
    })
    inputs = assemble_milp_inputs(ml_predictions)
    arcs = build_sequencing_arcs(inputs.flights, inputs.aircraft)
    model, variables = build_milp_model(inputs, arcs=arcs)

    for fid, y_var in variables["y"].items():
        model += y_var == 1

    solve_res = solve_milp_model(model, time_limit_sec=60.0)
    assert solve_res["status"] == "Optimal"
    assert solve_res["objective_usd"] == pytest.approx(inputs.objective_upper_bound_usd)

    summary = extract_and_validate_solution(model, variables, inputs, arcs, solve_res)
    assert summary["cancelled_flights"] == len(flights)
    assert summary["operated_flights"] == 0
    assert summary["cancellation_cost_usd"] == pytest.approx(9600.0)


def test_infeasible_model_rejects_solution_extraction():
    flights = load_flights()
    ml_predictions = pd.DataFrame({
        "flight_id": flights["flight_id"].tolist(),
        "delay_probability": 0.30,
        "cancellation_probability": 0.02,
    })
    inputs = assemble_milp_inputs(ml_predictions)
    arcs = build_sequencing_arcs(inputs.flights, inputs.aircraft)
    model, variables = build_milp_model(inputs, arcs=arcs)

    # Contradictory fixation: F001 both cancelled and operated
    model += variables["y"]["F001"] == 1
    model += variables["x"]["F001", "AC001"] == 1

    solve_res = solve_milp_model(model, time_limit_sec=30.0)
    assert solve_res["status"] == "Infeasible"
    assert solve_res["has_solution"] is False

    with pytest.raises(ValueError, match="without a valid incumbent"):
        extract_and_validate_solution(model, variables, inputs, arcs, solve_res)

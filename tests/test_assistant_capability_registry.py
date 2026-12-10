"""Tests for src.assistant.capability_registry (requirements B, J, and parts
of the testing checklist: #3 capability registry completeness, #4 invalid
operation parameters, #7/#8 compatible/incompatible aircraft assignment,
#23 unsupported passenger-connection request)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.assistant.capability_registry import (
    CAPABILITIES,
    UNSUPPORTED_CAPABILITIES,
    detect_conflicting_requests,
    list_capabilities,
    resolve_capability,
    validate_request,
)
from src.optimization.milp_inputs import assemble_milp_inputs, load_flights

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_CAPABILITIES = {
    "force_operate", "force_cancel", "retain_original_aircraft", "require_aircraft",
    "prohibit_assignment", "max_cancellations", "set_cancellation_penalty",
    "set_delay_penalty", "run_sensitivity_experiments", "compare_recovery_plans",
}


@pytest.fixture(scope="module")
def inputs():
    flights = load_flights()
    ml_predictions = pd.DataFrame({
        "flight_id": flights["flight_id"], "delay_probability": 0.3, "cancellation_probability": 0.02,
    })
    return assemble_milp_inputs(ml_predictions)


# ---- #3: capability registry completeness -------------------------------

def test_registry_covers_all_ten_required_capabilities():
    assert REQUIRED_CAPABILITIES <= set(CAPABILITIES)


def test_every_capability_declares_required_fields():
    for spec in CAPABILITIES.values():
        assert spec.name
        assert spec.description
        assert isinstance(spec.required_params, tuple)
        assert spec.execution_kind in {"additive_constraint", "rebuild_required", "orchestration"}


def test_list_capabilities_is_serializable_summary():
    summary = list_capabilities()
    assert len(summary) == len(CAPABILITIES)
    names = {c["name"] for c in summary}
    assert names == set(CAPABILITIES)


# ---- #4: invalid operation parameters ------------------------------------

def test_missing_required_parameter_is_rejected(inputs):
    result = validate_request("force_operate", {}, inputs)
    assert not result.ok
    assert "Missing required parameter" in result.errors[0]


def test_unknown_flight_id_is_rejected(inputs):
    result = validate_request("force_operate", {"flight_id": "F999"}, inputs)
    assert not result.ok
    assert "Unknown flight_id" in result.errors[0]


def test_unknown_aircraft_id_is_rejected(inputs):
    result = validate_request("require_aircraft", {"flight_id": "F001", "aircraft_id": "AC999"}, inputs)
    assert not result.ok


def test_max_cancellations_rejects_non_integer(inputs):
    result = validate_request("max_cancellations", {"max_count": "not-a-number"}, inputs)
    assert not result.ok


def test_max_cancellations_rejects_negative(inputs):
    result = validate_request("max_cancellations", {"max_count": -1}, inputs)
    assert not result.ok


def test_orchestration_capability_rejected_from_validate_request(inputs):
    result = validate_request("run_sensitivity_experiments", {}, inputs)
    assert not result.ok


# ---- #7 / #8: compatible / incompatible aircraft assignment --------------

def test_compatible_require_aircraft_is_accepted(inputs):
    # F001 requires A320; AC001 is an A320 aircraft.
    result = validate_request("require_aircraft", {"flight_id": "F001", "aircraft_id": "AC001"}, inputs)
    assert result.ok


def test_incompatible_require_aircraft_is_rejected(inputs):
    # F001 requires A320; AC002 is a B737 aircraft (see flight/aircraft fixtures).
    result = validate_request("require_aircraft", {"flight_id": "F001", "aircraft_id": "AC002"}, inputs)
    assert not result.ok
    assert "not compatible" in result.errors[0]


def test_incompatible_prohibit_assignment_is_a_documented_no_op(inputs):
    result = validate_request("prohibit_assignment", {"flight_id": "F001", "aircraft_id": "AC002"}, inputs)
    assert result.ok
    assert result.normalized_params.get("already_impossible_no_op") is True


# ---- #23: unsupported passenger-connection request ------------------------

def test_unsupported_passenger_connection_request_is_named_honestly():
    resolved = resolve_capability("passenger_connection_protection")
    assert resolved["supported"] is False
    assert "passenger" in resolved["reason"].lower()
    assert "connection" in resolved["reason"].lower()


def test_every_unsupported_capability_has_a_reason():
    for name, reason in UNSUPPORTED_CAPABILITIES.items():
        resolved = resolve_capability(name)
        assert resolved["supported"] is False
        assert resolved["reason"] == reason


def test_completely_unknown_capability_is_unsupported_not_an_error():
    resolved = resolve_capability("do_something_arbitrary")
    assert resolved["supported"] is False


# ---- conflicting request detection ----------------------------------------

def test_conflicting_force_operate_and_force_cancel_detected():
    requests = [
        {"capability": "force_operate", "params": {"flight_id": "F001"}},
        {"capability": "force_cancel", "params": {"flight_id": "F001"}},
    ]
    errors = detect_conflicting_requests(requests)
    assert errors
    assert "F001" in errors[0]


def test_non_conflicting_requests_pass():
    requests = [
        {"capability": "force_operate", "params": {"flight_id": "F001"}},
        {"capability": "force_cancel", "params": {"flight_id": "F002"}},
    ]
    assert detect_conflicting_requests(requests) == []


# ---- Fix 5: strict max_count / penalty validation ---------------------------

@pytest.mark.parametrize("bad", [True, False, np.bool_(True), 3.0, 2.5, "3", "", None, -1, np.int64(-1), 10**6, [1]])
def test_max_count_rejects_non_integral_or_out_of_range(inputs, bad):
    assert not validate_request("max_cancellations", {"max_count": bad}, inputs).ok


@pytest.mark.parametrize("good", [0, 1, np.int64(2), np.int32(3), len(load_flights())])
def test_max_count_accepts_integral_types_including_numpy(inputs, good):
    result = validate_request("max_cancellations", {"max_count": good}, inputs)
    assert result.ok
    assert type(result.normalized_params["max_count"]) is int


def test_max_count_above_flight_count_rejected(inputs):
    assert not validate_request("max_cancellations", {"max_count": len(load_flights()) + 1}, inputs).ok


@pytest.mark.parametrize("cap,key", [
    ("set_cancellation_penalty", "cancellation_cost_usd"), ("set_delay_penalty", "delay_cost_per_min_usd"),
])
@pytest.mark.parametrize("bad", [True, False, np.bool_(True), "5", "", None, float("nan"), float("inf"),
                                 float("-inf"), np.float64("nan"), -0.01, -5, [1.0]])
def test_penalties_reject_invalid_values(inputs, cap, key, bad):
    assert not validate_request(cap, {key: bad}, inputs).ok


@pytest.mark.parametrize("cap,key", [
    ("set_cancellation_penalty", "cancellation_cost_usd"), ("set_delay_penalty", "delay_cost_per_min_usd"),
])
@pytest.mark.parametrize("good", [0, 1, 2.5, np.int64(3), np.float64(4.5)])
def test_penalties_accept_finite_nonnegative_numbers(inputs, cap, key, good):
    result = validate_request(cap, {key: good}, inputs)
    assert result.ok
    assert type(result.normalized_params[key]) is float

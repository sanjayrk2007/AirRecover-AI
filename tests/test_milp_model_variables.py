import pandas as pd
from src.optimization.milp_inputs import (
    load_flights,
    assemble_milp_inputs,
)
from src.optimization.scenario_framework import build_network_scenarios
from src.optimization.milp_inputs import validate_and_filter_scenarios
from src.optimization.milp_arcs import build_sequencing_arcs
from src.optimization.milp_model import create_milp_variables

def main():

    # 1. Load operational flights.
    flights = load_flights()

    # 2. Create clearly labelled illustrative ML predictions.
    # These are for testing variable construction only.
    ml_predictions = pd.DataFrame({
        "flight_id": flights["flight_id"],
        "delay_probability": 0.30,
        "cancellation_probability": 0.02,
    })

    # 3. Assemble validated Milestone 1 inputs.
    inputs = assemble_milp_inputs(ml_predictions)

    # 4. Reuse the existing scenario framework.
    scenarios = build_network_scenarios(
        inputs.flights,
        ml_predictions,
    )

    retained_scenarios = validate_and_filter_scenarios(scenarios)

    scenario_names = [
        scenario.name
        for scenario in retained_scenarios
    ]

    # 5. Construct sequencing arcs.
    arcs = build_sequencing_arcs(
        inputs.flights,
        inputs.aircraft,
    )

    # 6. Create MILP variables.
    variables = create_milp_variables(
        flights=inputs.flights,
        aircraft=inputs.aircraft,
        arcs=arcs,
        compatibility_matrix=inputs.compatibility_matrix,
        scenario_names=scenario_names,
    )

    # 7. Print variable counts.
    print("\n=== MILP VARIABLE SUMMARY ===")

    for name in ["x", "y", "z", "u", "v", "d", "e"]:
        print(f"{name}: {len(variables[name])}")

    total = sum(
        len(variables[name])
        for name in ["x", "y", "z", "u", "v", "d", "e"]
    )

    print(f"\nTotal variables: {total}")

    print("\nCompatible pairs:", len(variables["compatible_pairs"]))
    print("Sequencing arcs:", len(arcs))
    print("Scenarios:", scenario_names)

    # 8. Verify variable types.
    print("\n=== VARIABLE TYPES ===")

    for name in ["x", "y", "z", "u", "v"]:
        assert all(
            variable.cat == "Integer"
            for variable in variables[name].values()
        )

    for name in ["d", "e"]:
        assert all(
            variable.cat == "Continuous"
            for variable in variables[name].values()
        )

    print("Binary variables: verified")
    print("Continuous variables: verified")

    print("\nAll variable checks passed!")


if __name__ == "__main__":
    main()

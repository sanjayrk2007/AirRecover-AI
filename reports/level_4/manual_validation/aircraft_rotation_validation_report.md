# Aircraft Rotation and Turnaround Feasibility Validation

Validation-only report for the three controlled-disruption cases (F001 initial_delay_minutes = 35 / 120 / 240). Produced by `scripts/validate_aircraft_rotations.py`, which re-solves each case via the unmodified MILP pipeline (same constraints, objective coefficients, scenario weights and solver settings as `scripts/run_controlled_disruption_tests.py`) and independently reconstructs rotations from the solver's own z/u/v sequencing decisions -- not from scheduled-time sorting.

**Turnaround method:** for consecutive flights i -> j on an aircraft, `available_turnaround(omega) = (scheduled_departure_j - scheduled_arrival_i) + (d[j,omega] - d[i,omega])`, where d[.,omega] is the MILP's own solved departure-delay variable for that flight in that scenario. This follows directly from rearranging the MILP's own turnaround constraint (C8), under its implicit assumption that flight block time is fixed (arrival delay = departure delay for the same flight). Each flight's delay is used exactly once per leg -- as the preceding flight's arrival-delay contribution, or as the following flight's own departure-delay contribution -- never both, so nothing is double-counted. Required turnaround: 45 minutes (aircraft.csv `min_turnaround_min`, confirmed identical for all four aircraft).

## flights.csv integrity check

- SHA-256 before this run: `7277de66aa2e30b09d49bfd14eb4f8bd853965f2721a96fbc034e5df160dcb00`
- SHA-256 after this run:  `7277de66aa2e30b09d49bfd14eb4f8bd853965f2721a96fbc034e5df160dcb00`
- **Result: UNCHANGED (match)**

## Overall verdict

**All reconstructed rotations are feasible in every case and every scenario.** No overlapping flights, no connectivity breaks, no turnaround violations (all available turnarounds, computed from the MILP's own scenario-specific delay variables, are >= 45 minutes), every first flight originates at its aircraft's home base, every assignment respects aircraft-type compatibility, cancelled flights are excluded from every rotation, and every operated flight is assigned to exactly one aircraft.

## Case: baseline (F001 imposed delay = 35 min)

Solver status: **Optimal** | Objective: **$389.52** | Operated: 16 | Cancelled: 0 | Reassigned: 0

Cancelled flights (excluded from all rotations): (none)

**Reconstructed rotations (from solved z/u/v, not scheduled-time sorting):**

- `AC001` (type A320, home base DFW): F001 -> F002 -> F003 -> F004  [complete]
- `AC002` (type B737, home base ORD): F005 -> F006 -> F007 -> F008  [complete]
- `AC003` (type A320, home base CLT): F009 -> F010 -> F011 -> F012  [complete]
- `AC004` (type B737, home base MIA): F013 -> F014 -> F015 -> F016  [complete]

All legs in every reconstructed rotation satisfy connectivity and the 45-minute turnaround requirement, in every one of the six scenarios (nominal, delay_p50, delay_p75, delay_p90, delay_tail, cancellation_stress).

**Worst-case (minimum) available turnaround per leg, across all six scenarios:**

| aircraft_id   | flight_i   | flight_j   |   min_available_turnaround_min |
|:--------------|:-----------|:-----------|-------------------------------:|
| AC001         | F001       | F002       |                             45 |
| AC001         | F002       | F003       |                             45 |
| AC001         | F003       | F004       |                             55 |
| AC002         | F005       | F006       |                             60 |
| AC002         | F006       | F007       |                             60 |
| AC002         | F007       | F008       |                             60 |
| AC003         | F009       | F010       |                             45 |
| AC003         | F010       | F011       |                             45 |
| AC003         | F011       | F012       |                             45 |
| AC004         | F013       | F014       |                             45 |
| AC004         | F014       | F015       |                             55 |
| AC004         | F015       | F016       |                             60 |

**Flight-level checks (single assignment / type compatibility / home base):**

All pass.

## Case: moderate (F001 imposed delay = 120 min)

Solver status: **Optimal** | Objective: **$1,654.53** | Operated: 16 | Cancelled: 0 | Reassigned: 0

Cancelled flights (excluded from all rotations): (none)

**Reconstructed rotations (from solved z/u/v, not scheduled-time sorting):**

- `AC001` (type A320, home base DFW): F001 -> F002 -> F003 -> F004  [complete]
- `AC002` (type B737, home base ORD): F005 -> F006 -> F007 -> F008  [complete]
- `AC003` (type A320, home base CLT): F009 -> F010 -> F011 -> F012  [complete]
- `AC004` (type B737, home base MIA): F013 -> F014 -> F015 -> F016  [complete]

All legs in every reconstructed rotation satisfy connectivity and the 45-minute turnaround requirement, in every one of the six scenarios (nominal, delay_p50, delay_p75, delay_p90, delay_tail, cancellation_stress).

**Worst-case (minimum) available turnaround per leg, across all six scenarios:**

| aircraft_id   | flight_i   | flight_j   |   min_available_turnaround_min |
|:--------------|:-----------|:-----------|-------------------------------:|
| AC001         | F001       | F002       |                             45 |
| AC001         | F002       | F003       |                             45 |
| AC001         | F003       | F004       |                             45 |
| AC002         | F005       | F006       |                             60 |
| AC002         | F006       | F007       |                             60 |
| AC002         | F007       | F008       |                             60 |
| AC003         | F009       | F010       |                             45 |
| AC003         | F010       | F011       |                             45 |
| AC003         | F011       | F012       |                             45 |
| AC004         | F013       | F014       |                             45 |
| AC004         | F014       | F015       |                             55 |
| AC004         | F015       | F016       |                             60 |

**Flight-level checks (single assignment / type compatibility / home base):**

All pass.

## Case: severe (F001 imposed delay = 240 min)

Solver status: **Optimal** | Objective: **$2,546.05** | Operated: 12 | Cancelled: 4 | Reassigned: 4

Cancelled flights (excluded from all rotations): ['F001', 'F002', 'F009', 'F010']

**Reconstructed rotations (from solved z/u/v, not scheduled-time sorting):**

- `AC001` (type A320, home base DFW): F011 -> F012  [complete]
- `AC002` (type B737, home base ORD): F005 -> F006 -> F007 -> F008  [complete]
- `AC003` (type A320, home base CLT): F003 -> F004  [complete]
- `AC004` (type B737, home base MIA): F013 -> F014 -> F015 -> F016  [complete]

**Note on AC001 / AC003 (severe case):** the solver cancels F001 and F002 (AC001's first two legs) and F009 and F010 (AC003's first two legs), then has AC001 operate what was originally AC003's second half (F011 DFW->ORD, F012 ORD->CLT) and AC003 operate what was originally AC001's second half (F003 CLT->MIA, F004 MIA->DFW). Both aircraft are type A320 (so the swap is type-compatible), and -- as it happens in this synthetic network -- F011 originates at DFW (AC001's home base) and F003 originates at CLT (AC003's home base), so the home-base-for-first-flight constraint is satisfied by each aircraft's NEW rotation despite neither flight being on that aircraft's original rotation. This is confirmed below, not assumed.

All legs in every reconstructed rotation satisfy connectivity and the 45-minute turnaround requirement, in every one of the six scenarios (nominal, delay_p50, delay_p75, delay_p90, delay_tail, cancellation_stress).

**Worst-case (minimum) available turnaround per leg, across all six scenarios:**

| aircraft_id   | flight_i   | flight_j   |   min_available_turnaround_min |
|:--------------|:-----------|:-----------|-------------------------------:|
| AC001         | F011       | F012       |                             60 |
| AC002         | F005       | F006       |                             60 |
| AC002         | F006       | F007       |                             60 |
| AC002         | F007       | F008       |                             60 |
| AC003         | F003       | F004       |                             60 |
| AC004         | F013       | F014       |                             45 |
| AC004         | F014       | F015       |                             55 |
| AC004         | F015       | F016       |                             60 |

**Flight-level checks (single assignment / type compatibility / home base):**

All pass.

## Missing-information policy

If any aircraft's rotation could not be fully reconstructed from the solved z/u/v variables in a given case (chain length mismatched against the flights assigned to that aircraft via x, a cycle, or no first-flight decision found), that case/aircraft's `leg_status` is set to `MISSING_INFORMATION` in `aircraft_rotation_legs.csv` with an explanatory `note`, and it is counted separately from `VIOLATION` in the overall verdict above -- it is never silently folded into a 'feasible' result.

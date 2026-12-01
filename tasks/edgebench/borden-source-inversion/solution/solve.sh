#!/bin/bash
# Oracle smoke: NOT a real solution. Runs the task's provided baseline_solver.py
# (writes a legal center-of-bounds answer.json) then one submission round-trip,
# proving agent-image boot + judge eval + history + final-grade wiring end to end
# (expected score: low, capped by the hidden-prediction quality — that's fine).
set -x
WS="${EDGEBENCH_WORKSPACE:-/home/workspace/borden_inverse}"
cd "$WS" || exit 1

# The baseline solver is provided in the work image; fall back to writing a
# minimal legal answer.json if it is ever missing, so the smoke still round-trips.
if [ -f baseline_solver.py ]; then
    python baseline_solver.py || true
fi
if [ ! -f answer.json ]; then
cat > answer.json <<'EOF'
{"source_type": "rectangular_region", "dimension": 3,
 "x_center": 0.0, "y_center": 0.0, "z_center": 0.0,
 "half_length_x": 1.0, "half_length_y": 1.0, "half_length_z": 1.0,
 "C0": 1.0, "t_start": 0.0, "duration": 1.0,
 "transport_model": {"equation_type": "advection_dispersion_reaction",
   "governing_equation": "R*dC/dt = div(D grad C) - v dot grad C - lambda*C + source",
   "velocity_m_per_day": 0.1, "alpha_L_m": 1.0, "alpha_TH_m": 0.1, "alpha_TV_m": 0.01,
   "porosity": 0.33, "retardation_factor": 1.0, "lambda_per_day": 0.0,
   "numerical_approach": "smoke stub"}, "method": "smoke stub"}
EOF
fi

bash /app/submit.sh

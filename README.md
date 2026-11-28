# Operation Dead Drop

An autonomous agent for the 8 x 8 mined-sector retrieval task. The agent starts at Mission Point `(1, 1)`, uses local tremor and file-range readings to build a knowledge base, retrieves the file, and returns it to the Mission Point before the 100-action limit.

## PEAS and environment

- **Performance:** extracted file at the Mission Point (25), alive at mission end (8), and remaining-action efficiency (up to 7, only after extraction). Overall mission performance is averaged across three hidden maps.
- **Environment:** 8 x 8 discrete grid; 3 to 5 fixed mines and one fixed file; Mission Point and its two neighbours are clear. It is partially observable because the map is hidden, deterministic because actions and sensor rules are fixed, and static because hazards and the file do not move.
- **Actuators:** `MOVE` north/east/south/west and `EXTRACT`.
- **Sensors:** current position, tremor, file distance band (`STRONG`, `WEAK`, `NONE`), last action result, carrying status, action count, and mission status.

## Agent design

`kb/propositional.py` stores one `Mine` and one `File` proposition per cell, applies the sensor and world rules, and performs unit propagation. `entails()` uses DPLL model checking to check additional literal consequences. The agent plans over known-safe cells with BFS, chooses information-gathering targets, and returns over visited safe cells after pickup. If no safe exploration target remains, it considers one frontier risk at a time using fused mine and file probabilities and only when the remaining action budget includes a return route and extraction.

`kb/fol.py` provides unification, forward chaining to a fixpoint, backward chaining with proof trees, and helpers to install the task rules and seed grid/percept facts. `kb/resolution.py` returns resolution derivations for a refutation. Intel reports are soft priors: claims contradicted by proven KB facts are ignored, and KB-safe/mined facts remain hard constraints. SIGINT clustering and signal-calibration regression contribute spatial file priors when their input CSVs are present.

## Run

Install dependencies and run the self-contained mock map or either organizer practice map:

```powershell
python -m pip install -r requirements.txt
python run_local.py mock
python run_local.py map_A
python run_local.py map_B
```

The mock and Map B write `trace.log`; Map A writes `trace_map_A.log`. Map runs print the simulator's extraction, survival, and action summary.

The organizer's shared `intel_history.csv` and `ping_calibration.csv` belong in `data/`. Each map's `intel_live.csv`, `sigint_pings.csv`, and `listening_posts.csv` belong under its `maps/map_A/` or `maps/map_B/` folder. The supplied `sim.py` exposes these paths to the agent. Run `python tools/build_ml_report.py map_B` to create `ml_report.md` and `roc.png` from real data. Do not use the synthetic data generator for final metrics.

## Submission checklist

Submit `agent.py`, `kb/`, `intel/`, `trace.log` from Map B, `ml_report.md`, `roc.png`, and this README. Run Maps A and B and the three hidden maps with the organizer's exact simulator before submission.

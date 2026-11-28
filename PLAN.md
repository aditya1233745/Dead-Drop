# 4-HOUR PLAN  (code freeze 12:40 - zip due)
## 9:30-9:45  Brief: pull sim.py + CSVs into data/ and root. Run `python run_local.py mock`.
## LOGIC PAIR  (A = KB/inference, B = agent loop/BFS/trace)
9:45-10:30  A: grid encoding + tell() rules | B: agent.py loop, BFS, trace.log format
10:30-11:00 A: entails() by model checking over relevant cells | B: pick-cell heuristic (max candidates eliminated), carry home via visited
11:00-12:15 Level 2: unify -> forward_chain -> backward_chain (Safe(3,4)?, Retrievable?) -> 1 resolution proof
Milestone 11:00: Map A with ZERO risky moves. Milestone 12:15: Map B with proofs in trace.log.
## ML PAIR  (C = classifier, D = cluster/regress + report)
9:45-11:15  C: intel_history -> classifier, confusion matrix, ROC/AUC | D: sigint clustering
11:15-12:15 C: cost threshold + score intel_live | D: regression on ping_calibration -> estimate file from listening_posts
Milestone: functions return {cell: p} and a file-location prior.
## MERGE 12:15-12:40  everyone
fuse.py: intel only as PRIORS for tie-breaks / calculated risk. Sensors beat intel. Test Maps A & B. Fill README, ml_report.md. Zip: agent.py, kb/, intel/, trace.log, ml_report.md, README.md.
## Risk rules
- Fallback: if time runs short, ship Level 1 agent that works over a fancy one that crashes.
- Hidden map has NO provably safe move: pick lowest-mine-probability cell, only when actions left allow, log justification (needed for the 5 pts).
- Commit often; test from a clean clone before 12:30.
## Bonus (only if spare): belief map (P(mine) heatmap), MLP vs your classifier.

---
## PROGRESS
[x] Organizer simulator, shared data, and practice maps installed.
[x] Propositional KB, unit propagation, DPLL entailment, BFS planning, proof trace, and calculated-risk fallback.
[x] FOL unification, forward/backward chaining, world-rule helpers, and resolution refutation.
[x] Logistic reliability classifier, confusion matrix, ROC/AUC, cost threshold, KMeans, regression, and intel fusion.
[x] Map A extracted alive with 63 actions left; Map B extracted alive with 17 actions left.
[x] Generated `ml_report.md` and `roc.png` from organizer data; Map B trace is `trace.log`.
[ ] Hidden-map runs and clean-clone check: hidden maps were not included in the supplied archive.

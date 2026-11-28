"""Fuse report reliability and spatial priors without overriding sensor facts."""
import os
import csv
from grid import all_cells

def fused_beliefs(kb, report_probs=None, live_csv="data/intel_live.csv", file_prior=None,
                  pings_csv="data/sigint_pings.csv", calibration_csv="data/ping_calibration.csv",
                  posts_csv="data/listening_posts.csv"):
    """Return {cell: {'mine': p, 'file': p}}; known KB facts are hard constraints."""
    cells = all_cells()
    safe, mines, candidates = kb.proven_safe(), kb.proven_mines(), kb.file_candidates()
    mine_p = {c: 4 / 61 for c in cells}
    file_weights = {c: 0.0 for c in cells}
    prior = dict(file_prior or {})
    if not prior:
        try:
            from intel.cluster import file_prior as cluster_prior
            prior.update(cluster_prior(pings_csv))
        except (FileNotFoundError, ValueError, ImportError):
            pass
    if os.path.exists(calibration_csv) and os.path.exists(posts_csv):
        try:
            from intel.regression import fit, estimate_file
            regression_prior = estimate_file(fit(calibration_csv), posts_csv)["weights"]
            for cell, weight in regression_prior.items():
                prior[cell] = prior.get(cell, 1.0) * weight
        except (FileNotFoundError, ValueError, ImportError):
            pass
    for c in candidates:
        file_weights[c] = max(float(prior.get(c, 0.0)), 1e-12) if prior else 1.0
    if os.path.exists(live_csv):
        with open(live_csv, newline="", encoding="utf-8-sig") as stream:
            reports = list(csv.DictReader(stream))
        for report in reports:
            c = (int(report["row"]), int(report["col"]))
            if c not in mine_p: continue
            claim = str(report["claim"]).upper()
            rid = report["report_id"]
            accuracy = (report_probs or {}).get(rid, (report_probs or {}).get(str(rid), .5))
            accuracy = min(.999, max(.001, float(accuracy)))
            # A report contradicted by a percept-proven fact contributes nothing.
            if (claim == "MINE" and c in safe) or (claim == "CLEAR" and c in mines) or (claim == "FILE" and c not in candidates):
                continue
            if claim == "MINE":
                mine_p[c] = 1 - (1 - mine_p[c]) * (1 - accuracy)
                file_weights[c] = 0.0
            elif claim == "CLEAR":
                mine_p[c] *= (1 - accuracy)
            elif claim == "FILE":
                file_weights[c] += accuracy
                mine_p[c] *= (1 - accuracy)
    for c in safe: mine_p[c] = 0.0
    for c in mines: mine_p[c] = 1.0
    total = sum(file_weights.values())
    file_p = {c: (file_weights[c] / total if total else 0.0) for c in cells}
    if not kb.file_known and not any(file_p.values()) and candidates:
        file_p = {c: (1 / len(candidates) if c in candidates else 0.0) for c in cells}
    if kb.file_known:
        file_p = {c: (1.0 if c == kb.file_known else 0.0) for c in cells}
    return {c: {"mine": min(1.0, max(0.0, mine_p[c])), "file": file_p[c]} for c in cells}

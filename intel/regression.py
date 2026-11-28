"""Dependency-free linear calibration and listening-post range estimation."""
import csv as csvlib
import math
from grid import all_cells

def _solve(matrix, vector):
    a = [list(row) + [value] for row, value in zip(matrix, vector)]
    n = len(vector)
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-12: raise ValueError("calibration data has singular features")
        a[col], a[pivot] = a[pivot], a[col]
        scale = a[col][col]
        a[col] = [v / scale for v in a[col]]
        for row in range(n):
            if row == col: continue
            factor = a[row][col]
            a[row] = [x - factor*y for x, y in zip(a[row], a[col])]
    return [a[i][-1] for i in range(n)]

def fit(csv="data/ping_calibration.csv"):
    with open(csv, newline="", encoding="utf-8-sig") as stream:
        rows = list(csvlib.DictReader(stream))
    if not rows: raise ValueError("ping calibration data is empty")
    required = {"distance", "foliage", "strength_dbm"}
    missing = required - set(rows[0])
    if missing: raise ValueError(f"calibration data missing columns: {sorted(missing)}")
    X = [[float(row["distance"]), float(row["foliage"]), 1.0] for row in rows]
    y = [float(row["strength_dbm"]) for row in rows]
    xtx = [[sum(x[i]*x[j] for x in X) for j in range(3)] for i in range(3)]
    xty = [sum(x[i]*target for x, target in zip(X, y)) for i in range(3)]
    coefficients = _solve(xtx, xty)
    predicted = [sum(a*b for a, b in zip(x, coefficients)) for x in X]
    mean = sum(y)/len(y)
    residual = sum((actual-estimate)**2 for actual, estimate in zip(y, predicted))
    total = sum((actual-mean)**2 for actual in y)
    return {"coefficients": coefficients, "r2": 1-residual/total if total else 0.0,
            "rmse": math.sqrt(residual/len(y)), "rows": len(rows)}

def estimate_file(model, posts_csv="data/listening_posts.csv"):
    """Return the MAP grid cell and per-cell likelihood weights from listening posts."""
    with open(posts_csv, newline="", encoding="utf-8-sig") as stream:
        posts = list(csvlib.DictReader(stream))
    required = {"row", "col", "foliage", "strength_dbm"}
    missing = required - set(posts[0] if posts else {})
    if missing: raise ValueError(f"listening posts missing columns: {sorted(missing)}")
    slope, foliage_coef, intercept = model["coefficients"]
    if abs(slope) < 1e-9: raise ValueError("calibration model has no usable distance coefficient")
    ranges = [max(0.0, (float(post["strength_dbm"]) - intercept
                       - foliage_coef*float(post["foliage"])) / slope) for post in posts]
    locations = [(float(post["row"]), float(post["col"])) for post in posts]
    sigma = max(model["rmse"] / abs(slope), .5)
    errors = {}
    for cell in all_cells():
        distances = [math.hypot(row-cell[0], col-cell[1]) for row, col in locations]
        errors[cell] = sum((actual-estimated)**2 for actual, estimated in zip(distances, ranges)) / len(ranges)
    baseline = min(errors.values())
    weights = {cell: math.exp(-(error-baseline)/(2*sigma**2)) for cell, error in errors.items()}
    total = sum(weights.values())
    weights = {cell: value/total for cell, value in weights.items()}
    return {"cell": max(weights, key=weights.get), "weights": weights,
            "ranges": ranges, "range_sigma": sigma}

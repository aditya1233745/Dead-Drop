"""Small, dependency-free logistic classifier for intel report reliability."""
import csv
import math
import random
import struct
import zlib
from pathlib import Path

from intel.threshold import best_threshold

CAT, NUM = ["claim", "source"], ["age_hrs", "corroborations", "signal"]

def _read(path):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))

class LogisticModel:
    def __init__(self, categories, means, scales, weights):
        self.categories, self.means, self.scales, self.weights = categories, means, scales, weights

    def _vector(self, row):
        values = [1.0]
        for column, choices in zip(CAT, self.categories):
            value = str(row[column]).upper()
            values.extend(1.0 if value == choice else 0.0 for choice in choices)
        for i, column in enumerate(NUM):
            values.append((float(row[column]) - self.means[i]) / self.scales[i])
        return values

    def predict_proba(self, rows):
        out = []
        for row in rows:
            z = sum(w * x for w, x in zip(self.weights, self._vector(row)))
            probability = 1 / (1 + math.exp(-max(-35.0, min(35.0, z))))
            out.append([1 - probability, probability])
        return out

def _fit(rows, labels, epochs=900):
    categories = [sorted({str(row[col]).upper() for row in rows}) for col in CAT]
    numeric = [[float(row[col]) for row in rows] for col in NUM]
    means = [sum(values) / len(values) for values in numeric]
    scales = [max((sum((v - mean) ** 2 for v in values) / len(values)) ** .5, 1e-9)
              for values, mean in zip(numeric, means)]
    model = LogisticModel(categories, means, scales, [])
    X = [model._vector(row) for row in rows]
    weights = [0.0] * len(X[0])
    rate = .18
    for epoch in range(epochs):
        gradient = [0.0] * len(weights)
        for vector, target in zip(X, labels):
            z = sum(w * x for w, x in zip(weights, vector))
            prediction = 1 / (1 + math.exp(-max(-35.0, min(35.0, z))))
            error = prediction - target
            for i, value in enumerate(vector): gradient[i] += error * value
        scale = 1 / len(X)
        for i in range(len(weights)):
            regularization = .002 * weights[i] if i else 0.0
            weights[i] -= rate * (gradient[i] * scale + regularization)
        if epoch and epoch % 300 == 0: rate *= .8
    model.weights = weights
    return model

def _auc(labels, probabilities):
    positives = sum(labels); negatives = len(labels) - positives
    if not positives or not negatives: raise ValueError("history must contain both accurate and inaccurate reports")
    ranks = sorted(zip(probabilities, labels))
    rank_sum = 0.0; i = 0
    while i < len(ranks):
        j = i + 1
        while j < len(ranks) and ranks[j][0] == ranks[i][0]: j += 1
        average_rank = (i + 1 + j) / 2
        rank_sum += average_rank * sum(label for _, label in ranks[i:j])
        i = j
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)

def _roc(labels, probabilities):
    thresholds = sorted(set(probabilities), reverse=True)
    points = [(0.0, 0.0)]
    positives, negatives = sum(labels), len(labels) - sum(labels)
    for threshold in thresholds:
        tp = sum(p >= threshold and y == 1 for y, p in zip(labels, probabilities))
        fp = sum(p >= threshold and y == 0 for y, p in zip(labels, probabilities))
        points.append((fp / negatives, tp / positives))
    points.append((1.0, 1.0))
    return points

def _draw_roc_png(points, path):
    """Write a compact RGB ROC plot as a PNG using only the standard library."""
    width, height, margin = 480, 400, 42
    pixels = bytearray([255] * (width * height * 3))
    def pixel(x, y, color):
        if 0 <= x < width and 0 <= y < height:
            i = (y * width + x) * 3; pixels[i:i+3] = bytes(color)
    def line(x0, y0, x1, y1, color):
        dx, dy = abs(x1-x0), -abs(y1-y0); sx = 1 if x0 < x1 else -1; sy = 1 if y0 < y1 else -1
        err = dx + dy
        while True:
            pixel(x0, y0, color)
            if x0 == x1 and y0 == y1: break
            e2 = 2 * err
            if e2 >= dy: err += dy; x0 += sx
            if e2 <= dx: err += dx; y0 += sy
    x0, x1 = margin, width - margin
    y0, y1 = height - margin, margin
    for i in range(6):
        x = x0 + (x1-x0)*i//5; y = y0 - (y0-y1)*i//5
        line(x, y1, x, y0, (232, 232, 232)); line(x0, y, x1, y, (232, 232, 232))
    line(x0, y0, x1, y0, (30, 30, 30)); line(x0, y0, x0, y1, (30, 30, 30))
    line(x0, y0, x1, y1, (150, 150, 150))
    mapped = [(x0 + round(fpr*(x1-x0)), y0 - round(tpr*(y0-y1))) for fpr, tpr in points]
    for a, b in zip(mapped, mapped[1:]): line(*a, *b, (26, 104, 180))
    raw = b"".join(b"\0" + bytes(pixels[y*width*3:(y+1)*width*3]) for y in range(height))
    def chunk(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xffffffff)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    Path(path).write_bytes(png)

def train(history_csv="data/intel_history.csv", plot="roc.png", seed=0):
    rows = _read(history_csv)
    if not rows: raise ValueError("intel_history.csv is empty")
    groups = {0: [], 1: []}
    for row in rows:
        label = int(row["accurate"])
        if label not in groups: raise ValueError("accurate must contain only 0/1 labels")
        groups[label].append(row)
    rng = random.Random(seed); train_rows, test_rows = [], []
    for label, group in groups.items():
        rng.shuffle(group)
        cut = max(1, min(len(group)-1, round(.7 * len(group))))
        train_rows.extend(group[:cut]); test_rows.extend(group[cut:])
    if not test_rows or len(groups[0]) < 2 or len(groups[1]) < 2:
        raise ValueError("need at least two examples of each accuracy class")
    rng.shuffle(train_rows); rng.shuffle(test_rows)
    y_train = [int(row["accurate"]) for row in train_rows]
    y_test = [int(row["accurate"]) for row in test_rows]
    model = _fit(train_rows, y_train)
    probabilities = [pair[1] for pair in model.predict_proba(test_rows)]
    auc = _auc(y_test, probabilities)
    matrix = [[0, 0], [0, 0]]
    for actual, predicted in zip(y_test, probabilities): matrix[actual][int(predicted >= .5)] += 1
    threshold, cost = best_threshold(y_test, probabilities, cost_fp=50, cost_fn=30)
    _draw_roc_png(_roc(y_test, probabilities), plot)
    return model, {"best": "logreg", "y_test": y_test, "threshold": threshold,
                   "threshold_cost": cost, "logreg": {"auc": auc, "cm": matrix,
                   "p": probabilities, "roc": _roc(y_test, probabilities)}}

def score_reports(model, live_csv="data/intel_live.csv"):
    rows = _read(live_csv)
    probs = model.predict_proba(rows)
    return {row["report_id"]: pair[1] for row, pair in zip(rows, probs)}

if __name__ == "__main__":
    model, result = train()
    print("logreg AUC=%.3f confusion@0.5=%s threshold=%.3f" %
          (result["logreg"]["auc"], result["logreg"]["cm"], result["threshold"]))

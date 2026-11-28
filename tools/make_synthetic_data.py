"""Create synthetic stand-ins in data/ without overwriting organizer files."""
import csv
import os
import random

rng = random.Random(1)
os.makedirs("data", exist_ok=True)

def write_if_missing(name, fields, rows):
    path = os.path.join("data", name)
    if os.path.exists(path): return
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)

sources = ["DRONE", "INFORMANT", "SIGINT", "SATELLITE"]
quality = {"DRONE": .8, "INFORMANT": .45, "SIGINT": .65, "SATELLITE": .7}
history = []
for i in range(600):
    source = rng.choice(sources); age = rng.uniform(0, 48); corroborations = rng.randrange(4); signal = rng.random()
    probability = max(.02, min(.98, quality[source] - age/150 + corroborations*.07 + (signal-.5)*.3))
    history.append({"report_id": i, "row": rng.randrange(1,9), "col": rng.randrange(1,9),
                    "claim": rng.choice(["MINE", "CLEAR", "FILE"]), "source": source,
                    "age_hrs": round(age,1), "corroborations": corroborations,
                    "signal": round(signal,2), "accurate": int(rng.random() < probability)})
write_if_missing("intel_history.csv", ["report_id", "row", "col", "claim", "source", "age_hrs", "corroborations", "signal", "accurate"], history)

pings = []
for center, count in (((6,3),25), ((3,7),17)):
    for _ in range(count): pings.append({"x": round(rng.gauss(center[0], .7),2), "y": round(rng.gauss(center[1], .7),2)})
write_if_missing("sigint_pings.csv", ["x", "y"], pings)

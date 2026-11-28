"""Build the submission ML report and ROC plot from organizer-provided CSVs."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from intel.classifier import train
from intel.cluster import cluster
from intel.regression import estimate_file, fit

def main():
    map_name = sys.argv[1] if len(sys.argv) > 1 else "map_B"
    if map_name not in {"map_A", "map_B"}:
        raise SystemExit("Choose map_A or map_B for map-specific intel files.")
    map_dir = ROOT / "maps" / map_name
    model, metrics = train(str(ROOT / "data" / "intel_history.csv"), str(ROOT / "roc.png"))
    km, silhouettes, sizes = cluster(str(map_dir / "sigint_pings.csv"))
    regression = fit(str(ROOT / "data" / "ping_calibration.csv"))
    estimate = estimate_file(regression, str(map_dir / "listening_posts.csv"))
    report = [
        "# ML Report", "",
        "## Intel classifier", "",
        f"- Training: organizer intel_history.csv; 70/30 stratified train/test split (random seed 0).",
        f"- Map-specific spatial inputs: {map_name}.",
        f"- Classifier: logistic regression ({metrics['best']}); metrics use a held-out test split.",
    ]
    for name in ("logreg",):
        item = metrics[name]
        report.append(f"- {name}: ROC-AUC {item['auc']:.3f}; confusion matrix at 0.5 [ [TN, FP], [FN, TP] ] = {item['cm']}.")
    threshold = metrics["threshold"]
    cost = metrics["threshold_cost"]
    report += ["", "## Cost-based threshold", "",
               f"- Chosen threshold: {threshold:.3f} on held-out predictions for {metrics['best']}.",
               f"- Cost: 50 per false positive (trusting an inaccurate MINE/CLEAR claim) and 30 per false negative (missing an accurate FILE claim); observed total cost {cost['cost']:.1f} (FP={cost['false_positives']}, FN={cost['false_negatives']}).",
               "- The accuracy probability is used as a soft prior only; sensor-proven KB facts take precedence.",
               "", "## Spatial intelligence", "",
               f"- SIGINT KMeans selected k={km.n_clusters} by silhouette score: { {k: round(v, 3) for k, v in silhouettes.items()} }; cluster sizes={sizes}.",
               f"- Signal calibration linear regression: R^2={regression['r2']:.3f}, RMSE={regression['rmse']:.3f} dBm; estimated file cell from listening posts={estimate['cell']}.",
               "- Cluster and regression scores form spatial file priors used only to rank uncertain cells; proven facts remain fixed.",
               "", "## Artifact", "", "`roc.png` plots false-positive rate on x against true-positive rate on y.", ""]
    (ROOT / "ml_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {ROOT / 'ml_report.md'} and {ROOT / 'roc.png'}")

if __name__ == "__main__":
    main()

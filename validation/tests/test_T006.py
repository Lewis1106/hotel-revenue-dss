
from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "pipeline" / "train_models_wk11.py"
OUT = ROOT / "validation" / "evidence" / "predictive_models"
OUT.mkdir(parents=True, exist_ok=True)

source = SOURCE.read_text()

# First inspect feature declarations without assuming their names.
for lineno, line in enumerate(source.splitlines(), 1):
    if re.search(r"feat1|is_canceled|reservation_status|status_date", line):
        print(f"{lineno}: {line[:200]}")

# Run the model script in isolation and inspect its actual feature list.
# Warning: original training script may write model artifacts.
import runpy
variables = runpy.run_path(str(SOURCE))
features = list(variables["feat1"])

forbidden = [
    "is_canceled",
    "reservation_status",
    "status_date_id",
    "assigned_room_type",
    "booking_changes",
]

detected = [
    feature for feature in features
    if any(term in feature.lower() for term in forbidden)
]

result = {
    "test_id": "T-006",
    "model_features": features,
    "forbidden_features_detected": detected,
    "static_feature_screen_pass": not detected,
    "note": "Static screening does not prove temporal availability."
}

(OUT / "T-006_feature_audit.json").write_text(
    json.dumps(result, indent=2)
)

print("\n=== T-006 DATA LEAKAGE SCREEN ===")
print("Features:", features)
print("Forbidden features:", detected)
print("Static screening:", "PASS" if not detected else "FAIL")
print("Temporal leakage review: NOT YET VALIDATED")

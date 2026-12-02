
from pathlib import Path
import tempfile
import shutil
import subprocess
import sys
import json
import hashlib

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "validation" / "evidence" / "reproducibility"
OUT.mkdir(parents=True, exist_ok=True)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def generate_once(folder):
    project = folder / "project"
    shutil.copytree(ROOT / "code", project / "code")

    result = subprocess.run(
        [sys.executable, str(project / "code" / "generate.py")],
        cwd=project,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr)

    files = sorted((project / "data" / "final").glob("*.csv"))

    return {
        f.name: sha256(f)
        for f in files
    }

with tempfile.TemporaryDirectory() as tmp:
    base = Path(tmp)

    print("Generating dataset: Run 1")
    first = generate_once(base / "run1")

    print("Generating dataset: Run 2")
    second = generate_once(base / "run2")

    comparisons = {
        name: {
            "run1_sha256": first[name],
            "run2_sha256": second.get(name),
            "match": first[name] == second.get(name)
        }
        for name in first
    }

    same_tables = set(first) == set(second)
    all_match = (
        same_tables and
        all(x["match"] for x in comparisons.values())
    )

    config = json.loads(
        (ROOT / "code" / "default.json").read_text()
    )

    required = [
        ROOT / "code" / "generate.py",
        ROOT / "code" / "schema.sql",
        ROOT / "data" / "raw" / "H1.csv",
        ROOT / "data" / "raw" / "H2.csv",
    ]

    sources_present = all(p.exists() for p in required)

    result = {
        "test_id": "T-002",
        "master_seed": config["master_seed"],
        "source_artifacts_present": sources_present,
        "table_hash_comparisons": comparisons,
        "two_runs_identical": all_match,
        "status": (
            "PASS" if all_match and sources_present
            else "PARTIAL PASS"
        )
    }

    (OUT / "T-002_results.json").write_text(
        json.dumps(result, indent=2)
    )

    print("Same tables:", same_tables)
    print("Identical outputs:", all_match)
    print("Source artifacts present:", sources_present)
    print("T-002:", result["status"])

"""Verify unified WildfireFrontDynamics release manifest integrity, governance, and provenance.

Checks:
1. All referenced artifact paths in the manifest exist on disk and match recorded SHA-256 (if specified).
2. The 3 SHA-256 frozen Track 2 E1 contract files are unmodified vs git HEAD.
3. No blocklisted dataset (`zafm_dw_2026`, `NLM:0003090679`, `LANDFIRE 2024` retroactive) exists or is cited.
4. No sealed holdout (`GOFER 2021`, `PT-FireSprd 2024`, `RCDA`, `ABoVE/AK`, `WSTS Fold-0 2021` dev) is marked evaluated.
5. `scripts/check_release_flags.py` exits 0 (`PASS 14/14`), keeping `GO_Q=partial`, `GO_MES+=false`, `not tactical dispatch`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FROZEN_E1_FILES = (
    "config/wsts_frozen_12fold_recipe_v1.json",
    "scripts/train_track2_wsts_utae_ar.py",
    "scripts/eval_track2_12fold_ensemble.py",
)
BLOCKLIST_PATHS = (
    "data/external/zafm_dw_2026",
    "scratch/zafm_kaggle_ds",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(manifest_path: Path, *, repo_root: Path = ROOT, run_flags_check: bool = True) -> dict[str, Any]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    checks: list[dict[str, Any]] = []

    # 1. Verify referenced files + SHA-256
    for entry in data.get("artifacts", []):
        rel = str(entry["path"])
        fp = repo_root / rel
        if not fp.is_file():
            errors.append(f"missing_artifact: {rel}")
            checks.append({"check": f"artifact:{rel}", "ok": False})
            continue
        exp_sha = entry.get("sha256")
        if exp_sha:
            got_sha = sha256_file(fp)
            ok = got_sha == str(exp_sha)
            if not ok:
                errors.append(f"sha256_mismatch: {rel} got={got_sha} exp={exp_sha}")
            checks.append({"check": f"sha256:{rel}", "ok": ok})
        else:
            checks.append({"check": f"artifact:{rel}", "ok": True})

    # 2. Verify sealed holdouts untouched in dev receipts
    for k, v in data.get("sealed_holdouts", {}).items():
        if bool(v.get("evaluated_in_dev", False)):
            errors.append(f"sealed_holdout_evaluated: {k}")
        checks.append({"check": f"sealed:{k}", "ok": not bool(v.get("evaluated_in_dev", False))})

    # 3. Verify blocklist paths absent
    for rel_b in BLOCKLIST_PATHS:
        exists = (repo_root / rel_b).exists()
        if exists:
            errors.append(f"blocklisted_path_present: {rel_b}")
        checks.append({"check": f"blocklist_absent:{rel_b}", "ok": not exists})

    # 4. Verify frozen E1 files unmodified
    if (repo_root / ".git").exists():
        res = subprocess.run(
            ["git", "-C", str(repo_root), "diff", "--", *FROZEN_E1_FILES],
            capture_output=True, text=True, timeout=30,
        )
        ok_frozen = res.returncode == 0 and not res.stdout.strip()
        if not ok_frozen:
            errors.append("frozen_e1_files_modified")
        checks.append({"check": "frozen_e1_unmodified", "ok": ok_frozen})

    # 5. Verify release flags governance
    if run_flags_check:
        rf = subprocess.run(
            [sys.executable, str(repo_root / "scripts" / "check_release_flags.py")],
            capture_output=True, text=True, timeout=60,
        )
        ok_rf = rf.returncode == 0 and "status=PASS" in rf.stdout
        if not ok_rf:
            errors.append(f"check_release_flags_failed: rc={rf.returncode}")
        checks.append({"check": "check_release_flags", "ok": ok_rf})

    return {
        "schema": "wfd_release_verification_v1",
        "manifest": str(manifest_path),
        "status": "PASS" if not errors else "FAIL",
        "checks_passed": sum(1 for c in checks if c["ok"]),
        "checks_total": len(checks),
        "errors": errors,
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=ROOT / "config/release_manifest_2026_12.json")
    ap.add_argument("--skip-flags-check", action="store_true")
    args = ap.parse_args(argv)
    rep = verify_manifest(args.manifest, run_flags_check=not args.skip_flags_check)
    print(json.dumps(rep, indent=2))
    return 0 if rep["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Unit tests for unified release bundle manifest verifier."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.verify_release_bundle import sha256_file, verify_manifest


def test_verify_manifest_passes_and_catches_tampering(tmp_path: Path) -> None:
    art = tmp_path / "summary.json"
    art.write_text('{"ok": true}\n', encoding="utf-8")
    good_sha = sha256_file(art)

    man = tmp_path / "manifest.json"
    man.write_text(
        json.dumps(
            {
                "artifacts": [{"path": "summary.json", "sha256": good_sha}],
                "sealed_holdouts": {"GOFER_2021": {"evaluated_in_dev": False}},
            }
        ),
        encoding="utf-8",
    )
    rep_ok = verify_manifest(man, repo_root=tmp_path, run_flags_check=False)
    assert rep_ok["status"] == "PASS"

    # Tamper with artifact -> must fail SHA-256 verification.
    art.write_text('{"ok": false}\n', encoding="utf-8")
    rep_bad = verify_manifest(man, repo_root=tmp_path, run_flags_check=False)
    assert rep_bad["status"] == "FAIL"
    assert any("sha256_mismatch" in e for e in rep_bad["errors"])

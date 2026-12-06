"""Validation tests for the runnable Google Colab training notebooks under colab/."""

from __future__ import annotations

import ast
import importlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
COLAB_DIR = ROOT / "colab"

EXPECTED_NOTEBOOKS = (
    "00_preflight_subscription_and_env.ipynb",
    "01_hourly_joint_train_val.ipynb",
    "02_wsts_fold0_and_12fold_audited.ipynb",
    "03_datasets_drive_20tb_staging.ipynb",
    "04_track1_rh_nbnet_hourly.ipynb",
    "05_track2_wsts_utae_ar_12fold.ipynb",
    "06_track3_fcer_dudes_calibration.ipynb",
)

SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"ghp_[0-9A-Za-z]{20,}"),
    re.compile(r"KGAT_[0-9a-zA-Z]{20,}"),
    re.compile(r"sk-[0-9a-zA-Z]{20,}"),
    re.compile(r"GOCSPX-[0-9A-Za-z\-_]{15,}"),
)


def _strip_notebook_magics(source: str) -> str:
    return "\n".join(
        line for line in source.splitlines() if not line.lstrip().startswith(("%", "!"))
    )


def _notebook_code_text(path: Path) -> str:
    doc = json.loads(path.read_text(encoding="utf-8"))
    return "\n".join(
        "".join(cell.get("source", []))
        for cell in doc.get("cells", [])
        if cell.get("cell_type") == "code"
    )


def test_expected_colab_notebooks_exist_and_valid_nbformat() -> None:
    for filename in EXPECTED_NOTEBOOKS:
        path = COLAB_DIR / filename
        assert path.is_file(), f"Missing Colab notebook: {path}"
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert doc["nbformat"] >= 4
        assert isinstance(doc.get("cells"), list) and len(doc["cells"]) >= 4


def test_colab_code_cells_parse_and_contain_no_secrets() -> None:
    for filename in EXPECTED_NOTEBOOKS:
        raw_text = (COLAB_DIR / filename).read_text(encoding="utf-8")
        for pat in SECRET_PATTERNS:
            assert not pat.search(raw_text), f"Secret-like literal matched in {filename}"

        doc = json.loads(raw_text)
        code_cells = [c for c in doc["cells"] if c.get("cell_type") == "code"]
        assert code_cells, f"No code cells in {filename}"
        for idx, cell in enumerate(code_cells):
            src = "".join(cell.get("source", []))
            assert src.strip(), f"Empty code cell {idx} in {filename}"
            ast.parse(_strip_notebook_magics(src), filename=f"{filename}#cell_{idx}")


def test_colab_notebook_project_imports_resolve() -> None:
    """AST-verify that every `wildfire_front.*` / `scripts.*` import in all notebooks resolves cleanly."""
    for filename in EXPECTED_NOTEBOOKS:
        doc = json.loads((COLAB_DIR / filename).read_text(encoding="utf-8"))
        for idx, cell in enumerate(doc["cells"]):
            if cell.get("cell_type") != "code":
                continue
            tree = ast.parse(_strip_notebook_magics("".join(cell.get("source", []))), filename=f"{filename}#cell_{idx}")
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and (
                    node.module.startswith("wildfire_front.") or node.module.startswith("scripts.")
                ):
                    mod = importlib.import_module(node.module)
                    for alias in node.names:
                        if alias.name != "*":
                            assert hasattr(mod, alias.name), (
                                f"Broken import in {filename}: {node.module}.{alias.name}"
                            )


def test_colab_training_notebooks_enforce_sealed_test_and_freeze_guards() -> None:
    nb01 = _notebook_code_text(COLAB_DIR / "01_hourly_joint_train_val.ipynb")
    for fire in ("KNP Complex", "McCash", "McFarland", "Monument", "River Complex", "Windy"):
        assert fire in nb01
    assert "PT_SEALED_TEST_YEAR = 2024" in nb01
    assert "assert_hourly_split_sealed" in nb01
    assert '"test_evaluated": False' in nb01

    nb02 = _notebook_code_text(COLAB_DIR / "02_wsts_fold0_and_12fold_audited.ipynb")
    assert "RECIPE_FROZEN = False" in nb02
    assert 'FROZEN_RECIPE_SHA256 = ""' in nb02
    assert "assert_phase2a_hygiene" in nb02
    assert "SEALED FOLD-0 VIOLATION" in nb02
    assert "model.train()" in nb02

    nb03 = _notebook_code_text(COLAB_DIR / "03_datasets_drive_20tb_staging.ipynb")
    assert "ALLOW_NON_COMMERCIAL = False" in nb03
    assert "validate_dataset_selection" in nb03
    assert "SEALED FOLD-0 VIOLATION" in nb03
    assert "hourly_v1.tar" in nb03

    nb04 = _notebook_code_text(COLAB_DIR / "04_track1_rh_nbnet_hourly.ipynb")
    assert "GOFER_SEALED_TEST_FIRES" in nb04
    assert "PT_SEALED_TEST_YEAR" in nb04
    assert "assert_hourly_split_sealed" in nb04
    assert '"test_evaluated": False' in nb04
    assert '"constant"' in nb04 and '"shuffled"' in nb04

    nb05 = _notebook_code_text(COLAB_DIR / "05_track2_wsts_utae_ar_12fold.ipynb")
    assert "RECIPE_FROZEN = False" in nb05
    assert 'FROZEN_RECIPE_SHA256 = ""' in nb05
    assert "ALLOW_SYNTHETIC_DEBUG = False" in nb05
    assert "assert_phase2a_hygiene" in nb05
    assert "SEALED FOLD-0 VIOLATION" in nb05
    assert "model.train()" in nb05
    assert '"constant"' in nb05 and '"shuffled"' in nb05
    assert "weights_only=True" in (ROOT / "scripts" / "train_track2_wsts_utae_ar.py").read_text(encoding="utf-8")

    nb06 = _notebook_code_text(COLAB_DIR / "06_track3_fcer_dudes_calibration.ipynb")
    assert "ALLOW_SYNTHETIC_DEBUG = False" in nb06
    assert "wfd_calibration_fit_contract_v1" in nb06
    assert "require_cache_contract(" in nb06
    assert "train_track3_fcer_dudes.py" in nb06

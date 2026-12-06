"""Validation tests for the runnable Google Colab training notebooks under colab/."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLAB_DIR = ROOT / "colab"

EXPECTED_NOTEBOOKS = (
    "00_preflight_subscription_and_env.ipynb",
    "01_hourly_joint_train_val.ipynb",
    "02_wsts_fold0_and_12fold_audited.ipynb",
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


def _notebook_code_text(path: Path) -> str:
    doc = json.loads(path.read_text(encoding="utf-8"))
    return "\n".join(
        "".join(cell.get("source", []))
        for cell in doc.get("cells", [])
        if cell.get("cell_type") == "code"
    )


def test_colab_training_notebooks_enforce_sealed_test_and_freeze_guards() -> None:
    nb01 = _notebook_code_text(COLAB_DIR / "01_hourly_joint_train_val.ipynb")
    assert "GOFER_SEALED_TEST_FIRES" in nb01
    assert "PT_SEALED_TEST_YEAR = 2024" in nb01
    assert "assert_hourly_split_sealed" in nb01
    assert '"test_evaluated": False' in nb01

    nb02 = _notebook_code_text(COLAB_DIR / "02_wsts_fold0_and_12fold_audited.ipynb")
    assert "RECIPE_FROZEN = False" in nb02
    assert 'FROZEN_RECIPE_SHA256 = ""' in nb02
    assert "assert_phase2a_hygiene" in nb02
    assert "SEALED FOLD-0 VIOLATION" in nb02
    assert "model.train()" in nb02

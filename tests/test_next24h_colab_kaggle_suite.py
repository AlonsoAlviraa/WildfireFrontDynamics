"""Validation tests for the next-24h Colab notebooks, Kaggle bundles, and Zenodo WSTS stager."""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio

h5py = pytest.importorskip("h5py")
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.stage_wsts_zenodo_hdf5 import (  # noqa: E402
    assert_no_2021,
    convert_fire_tifs_to_hdf5,
    symlink_existing_years,
)
from wildfire_front.ml.wsts_12fold_protocol import (  # noqa: E402
    metadata_fold0_selection_rejects_test,
)

NEW_COLAB_NOTEBOOKS = (
    ROOT / "colab" / "07_track2_12fold_e1_campaign_24h.ipynb",
    ROOT / "colab" / "08_track1_v6_enriched_25ch_hourly_24h.ipynb",
    ROOT / "colab" / "09_track2_v2_hf_backbones_and_track3_dudes_24h.ipynb",
)

KAGGLE_JOB_DIRS = (
    ROOT / "kaggle_job" / "next24h" / "k1_track1_v6_enriched_25ch",
    ROOT / "kaggle_job" / "next24h" / "k2_track2_v2_hf_backbones_fold0",
    ROOT / "kaggle_job" / "next24h" / "k3_track2_v2_ablation_dudes_fold0",
    ROOT / "kaggle_job" / "next24h" / "k4_track2_12fold_e1_fold_worker",
)

FROZEN_SHA256 = {
    "scripts/train_track2_wsts_utae_ar.py": "77bc80aa834d78dc7d419cc2e7ed7daf08531149f605fb2f3c5aa23698d6b3e5",
    "scripts/eval_track2_12fold_ensemble.py": "07811559cc4ff2c8172a7ae7c86d77481dea7f53e7af65a5cf55725b57786cb8",
    "config/wsts_frozen_12fold_recipe_v1.json": "3e488b3e43b967eaeecd028f9355c81e8a4853e68fd142b2dcb92d4a3a6505ae",
}

SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"ghp_[0-9A-Za-z]{20,}"),
    re.compile(r"KGAT_[0-9a-zA-Z]{20,}"),
    re.compile(r"sk-[0-9a-zA-Z]{20,}"),
    re.compile(r"GOCSPX-[0-9A-Za-z\-_]{15,}"),
)


def _strip_magics(src: str) -> str:
    return "\n".join(line for line in src.splitlines() if not line.lstrip().startswith(("%", "!")))


def _all_notebooks() -> list[Path]:
    nbs = list(NEW_COLAB_NOTEBOOKS)
    for jdir in KAGGLE_JOB_DIRS:
        matches = sorted(jdir.glob("*.ipynb"))
        assert len(matches) == 1, f"Expected 1 notebook in {jdir}, found {matches}"
        nbs.append(matches[0])
    return nbs


def test_frozen_track2_hashes_untouched() -> None:
    for rel_path, expected in FROZEN_SHA256.items():
        obs = hashlib.sha256((ROOT / rel_path).read_bytes()).hexdigest()
        assert obs == expected, f"Frozen Track 2 hash altered for {rel_path}: {obs} != {expected}"


def test_all_next24h_notebooks_valid_ast_imports_and_no_secrets() -> None:
    for nb_path in _all_notebooks():
        assert nb_path.is_file(), f"Missing notebook: {nb_path}"
        raw = nb_path.read_text(encoding="utf-8")
        for pat in SECRET_PATTERNS:
            assert not pat.search(raw), f"Secret-like literal matched in {nb_path.name}"
        doc = json.loads(raw)
        assert doc["nbformat"] >= 4
        code_cells = [c for c in doc.get("cells", []) if c.get("cell_type") == "code"]
        assert code_cells, f"No code cells in {nb_path}"
        for idx, cell in enumerate(code_cells):
            src = "".join(cell.get("source", []))
            assert src.strip(), f"Empty code cell {idx} in {nb_path}"
            tree = ast.parse(_strip_magics(src), filename=f"{nb_path.name}#cell_{idx}")
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and (
                    node.module.startswith("wildfire_front.") or node.module.startswith("scripts.")
                ):
                    mod = importlib.import_module(node.module)
                    for alias in node.names:
                        if alias.name != "*":
                            assert hasattr(mod, alias.name), (
                                f"Unresolved import {node.module}.{alias.name} in {nb_path.name}"
                            )


def test_kaggle_job_scripts_ascii_ast_and_metadata_contracts() -> None:
    for jdir in KAGGLE_JOB_DIRS:
        meta_path = jdir / "kernel-metadata.json"
        assert meta_path.is_file(), f"Missing metadata: {meta_path}"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["is_private"] is True
        assert meta["enable_gpu"] is True
        assert meta["enable_internet"] is True
        code_path = jdir / str(meta["code_file"])
        assert code_path.is_file(), f"Missing code_file {code_path}"
        raw_py = code_path.read_text(encoding="utf-8")
        assert raw_py.isascii(), f"Non-ASCII / emoji characters forbidden in {code_path.name}"
        for pat in SECRET_PATTERNS:
            assert not pat.search(raw_py), f"Secret-like literal in {code_path.name}"
        ast.parse(raw_py, filename=str(code_path))

    k1_meta = json.loads((KAGGLE_JOB_DIRS[0] / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert "alonsoalvira/wfd-gofer-enriched-trainval-v1" in k1_meta["dataset_sources"]

    for fold0_dir in (KAGGLE_JOB_DIRS[1], KAGGLE_JOB_DIRS[2]):
        f0_meta = json.loads((fold0_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert metadata_fold0_selection_rejects_test(f0_meta["dataset_sources"]), (
            f"Fold-0 metadata rejected for {fold0_dir.name}: {f0_meta['dataset_sources']}"
        )


def test_stage_wsts_zenodo_hdf5_conversion_and_guards(tmp_path: Path) -> None:
    fire_dir = tmp_path / "raw" / "fire_test_001"
    fire_dir.mkdir(parents=True)
    transform = from_origin(-120.0, 40.0, 0.005, 0.005)
    dates = ("2020-08-01_test.tif", "2020-08-02_test.tif")
    for idx, fname in enumerate(dates):
        arr = np.full((23, 8, 8), float(idx + 1), dtype=np.float32)
        arr[-1, 0, 0] = np.nan
        arr[-1, 1, 1] = 250.0
        with rasterio.open(
            fire_dir / fname,
            "w",
            driver="GTiff",
            height=8,
            width=8,
            count=23,
            dtype="float32",
            crs="EPSG:4326",
            transform=transform,
        ) as dst:
            dst.write(arr)

    out_h5 = tmp_path / "hdf5" / "2020" / "fire_test_001.hdf5"
    convert_fire_tifs_to_hdf5(fire_dir, out_h5, 2020)
    assert out_h5.is_file()
    with h5py.File(out_h5, "r") as hf:
        dset = hf["data"]
        assert dset.shape == (2, 23, 8, 8)
        assert dset.compression == "lzf"
        assert np.isfinite(dset[:, -1]).all()
        assert float(dset[0, -1, 0, 0]) == pytest.approx(0.0)
        assert float(dset[0, -1, 1, 1]) == pytest.approx(2.0)
        assert str(dset.attrs["year"]) == "2020"
        assert str(dset.attrs["fire_name"]) == "fire_test_001"
        assert len(dset.attrs["img_dates"]) == 2
        assert "lnglat" in dset.attrs

    link_root = tmp_path / "linked"
    counts = symlink_existing_years(tmp_path / "hdf5", link_root, (2020,))
    assert counts[2020] == 1
    assert (link_root / "2020" / "fire_test_001.hdf5").is_file()

    assert_no_2021(link_root, (2018, 2019, 2020))
    with pytest.raises(RuntimeError, match="SEALED FOLD-0 VIOLATION"):
        assert_no_2021(link_root, (2018, 2021))
    leak_file = link_root / "2021" / "fire_bad.hdf5"
    leak_file.parent.mkdir(parents=True, exist_ok=True)
    leak_file.write_bytes(b"leak")
    with pytest.raises(RuntimeError, match="SEALED FOLD-0 VIOLATION"):
        assert_no_2021(link_root, (2020,))

"""Tests for dataset licensing isolation, disk preflight, and leakage firewall rules."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from scripts.stage_pyrostack_and_eu_datasets import (
    build_pyrostack_leakage_firewall,
    check_disk_budget,
    load_registry,
    validate_dataset_selection,
)


def test_non_commercial_dataset_blocked_without_explicit_flag() -> None:
    reg = load_registry()
    nc_entry = next(d for d in reg["datasets"] if d["id"] == "dailywildfire_can_nc")
    with pytest.raises(PermissionError):
        validate_dataset_selection(nc_entry, allow_non_commercial=False)
    validate_dataset_selection(nc_entry, allow_non_commercial=True)

    wsts_v2 = next(d for d in reg["datasets"] if d["id"] == "wsts_v2_external")
    with pytest.raises(RuntimeError):
        validate_dataset_selection(wsts_v2, allow_non_commercial=False, allow_full_wsts_v2_zip=True)


def test_disk_budget_guard_rejects_excessive_request(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        check_disk_budget(tmp_path, required_gb=1e9)


def test_pyrostack_leakage_firewall_blocks_gofer_2021_and_wsts_fold_years(tmp_path: Path) -> None:
    reg = load_registry()
    assert set(reg["sealed_splits"]["gofer_test_fires_2021"]) == {
        "KNP Complex",
        "McCash",
        "McFarland",
        "Monument",
        "River Complex",
        "Windy",
    }

    manifest = tmp_path / "manifest.csv"
    rows = [
        {"Year": "2021", "Incid_Name": "DIXIE", "Event_ID": "CA_DIXIE_2021"},
        {"Year": "2021", "Incid_Name": "KNP COMPLEX", "Event_ID": "CA_KNP_2021"},
        {"Year": "2021", "Incid_Name": "MCCASH", "Event_ID": "CA_MCCASH_2021"},
        {"Year": "2021", "Incid_Name": "MCFARLAND", "Event_ID": "CA_MCFARLAND_2021"},
        {"Year": "2021", "Incid_Name": "RIVER COMPLEX", "Event_ID": "CA_RIVER_2021"},
        {"Year": "2021", "Incid_Name": "CALDOR", "Event_ID": "CA_CALDOR_2021"},
        {"Year": "2020", "Incid_Name": "CREEK", "Event_ID": "CA_CREEK_2020"},
        {"Year": "2022", "Incid_Name": "MOSQUITO", "Event_ID": "CA_MOSQUITO_2022"},
        {"Year": "2019", "Incid_Name": "WALKER", "Event_ID": "CA_WALKER_2019"},
    ]
    with manifest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["Year", "Incid_Name", "Event_ID"])
        writer.writeheader()
        writer.writerows(rows)

    fw0 = build_pyrostack_leakage_firewall(manifest, active_wsts_fold_id=0)
    assert fw0["allowed_pyrostack_event_ids"] == ["CA_MOSQUITO_2022", "CA_WALKER_2019"]

    # Even on WSTS fold 4 (where 2021 is train_year, blocked=(2019, 2020)), ALL 11 GOFER 2021 fires remain blocked!
    fw4 = build_pyrostack_leakage_firewall(manifest, active_wsts_fold_id=4)
    assert fw4["allowed_pyrostack_event_ids"] == ["CA_MOSQUITO_2022"]
    excluded_ids_4 = {r["event_id"] for r in fw4["excluded_samples"]}
    assert {
        "CA_DIXIE_2021",
        "CA_KNP_2021",
        "CA_MCCASH_2021",
        "CA_MCFARLAND_2021",
        "CA_RIVER_2021",
        "CA_CALDOR_2021",
        "CA_CREEK_2020",
        "CA_WALKER_2019",
    }.issubset(excluded_ids_4)

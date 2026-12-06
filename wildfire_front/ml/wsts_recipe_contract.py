"""Auditable recipe declarations; hashes alone cannot certify methodology.

This validates a declaration and source binding, not its historical truth.
Independent execution/chronology review remains necessary.
"""
import re

from wildfire_front.ml.wsts_12fold_protocol import official_fold_row

SCHEMA = "wfd_wsts_common_recipe_v1"


def recipe_errors(recipe, *, fold_id, runner_sha256):
    if type(fold_id) is not int or not 0 <= fold_id < 12:
        return ["invalid_evidence_fold_identity"]
    if not isinstance(recipe, dict) or recipe.get("schema") != SCHEMA:
        return ["invalid_recipe_schema"]
    errors = []
    required = {
        "status": "frozen_before_new_campaign_test",
        "dataset": "WildfireSpreadTS_2018_2021",
        "metric": "pooled_valid_pixel_ap_tiled128",
        "checkpoint_selection": "best_validation_ap",
        "test_used_for_selection": False,
        "historical_test_exposure_disclosed": True,
    }
    for key, expected in required.items():
        if type(recipe.get(key)) is not type(expected) or recipe.get(key) != expected:
            errors.append(f"invalid_recipe_{key}")
    exposure = recipe.get("historical_test_exposure")
    if not isinstance(exposure, str) or not exposure.strip():
        errors.append("missing_recipe_historical_test_exposure")
    protocol = recipe.get("training_protocol")
    if not isinstance(protocol, dict) or any(not protocol.get(k) for k in (
        "architecture", "features", "initialization", "optimizer", "budget", "seed_policy", "normalization"
    )):
        errors.append("incomplete_recipe_training_protocol")
    jobs = recipe.get("fold_runners")
    if not isinstance(jobs, list) or len(jobs) != 12:
        return errors + ["invalid_recipe_fold_coverage"]
    by_fold = {}
    for job in jobs:
        if not isinstance(job, dict) or type(job.get("fold_id")) is not int or not 0 <= job["fold_id"] < 12:
            errors.append("invalid_recipe_fold_identity")
            continue
        index = job["fold_id"]
        if index in by_fold:
            errors.append("duplicate_recipe_fold")
        by_fold[index] = job
        expected = official_fold_row(index)
        if any(job.get(k) != expected[k] for k in ("train_years", "val_year", "test_year")):
            errors.append("recipe_fold_years_mismatch")
        if not re.fullmatch(r"[0-9a-f]{64}", str(job.get("runner_sha256", ""))):
            errors.append("invalid_recipe_runner_hash")
    if set(by_fold) != set(range(12)):
        errors.append("invalid_recipe_fold_coverage")
    if by_fold.get(fold_id, {}).get("runner_sha256") != runner_sha256:
        errors.append("recipe_runner_binding_mismatch")
    return errors

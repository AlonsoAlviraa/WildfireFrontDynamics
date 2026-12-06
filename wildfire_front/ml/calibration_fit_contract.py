"""Bind cached calibration features to the actual model, VAL bytes and target."""
import hashlib
import json
import math
import re


def fit_contract(binding, paths, *, tau_iou, mask_threshold):
    if not binding.get("product_id") or not binding.get("protocol_id") or not re.fullmatch(
        r"[0-9a-f]{64}", str(binding.get("model_sha256", ""))
    ):
        raise ValueError("Calibration fit needs a complete model/product/protocol binding")
    for value in (tau_iou, mask_threshold):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Calibration target thresholds must be finite in [0, 1]")
    records = []
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        records.append([path.name, digest.hexdigest()])
    if not records:
        raise ValueError("Calibration fit needs nonempty VAL data")
    encoded = json.dumps(records, separators=(",", ":")).encode()
    return dict(schema="wfd_calibration_fit_contract_v1", **binding,
                val_data_sha256=hashlib.sha256(encoded).hexdigest(),
                n_source_patches=len(records), tau_iou=float(tau_iou),
                mask_threshold=float(mask_threshold), feature_contract="head_a_entropy_disagreement_margin_v1")


def require_cache_contract(cache, expected):
    if "fit_contract_json" not in cache:
        raise ValueError("Calibration cache lacks byte-bound fit contract; regenerate it")
    try:
        observed = json.loads(str(cache["fit_contract_json"].item()))
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError("Malformed calibration cache contract") from exc
    if observed != expected:
        raise ValueError("Calibration cache model/data/target contract differs; regenerate it")

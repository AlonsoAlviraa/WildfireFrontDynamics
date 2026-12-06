"""Official WSTS 12-fold year table and sealed TEST dataset slugs.

Fold-0 train/val selection never attaches these TEST slugs or all-fold.
Each fold's TEST year is opened only on that fold's frozen worker.
"""

from __future__ import annotations

from typing import Any

# Official FireSpreadDataModule.split_fires: (train_a, train_b, val, test).
OFFICIAL_YEAR_FOLDS: tuple[tuple[int, int, int, int], ...] = (
    (2018, 2019, 2020, 2021),
    (2018, 2019, 2021, 2020),
    (2018, 2020, 2019, 2021),
    (2018, 2020, 2021, 2019),
    (2018, 2021, 2019, 2020),
    (2018, 2021, 2020, 2019),
    (2019, 2020, 2018, 2021),
    (2019, 2020, 2021, 2018),
    (2019, 2021, 2018, 2020),
    (2019, 2021, 2020, 2018),
    (2020, 2021, 2018, 2019),
    (2020, 2021, 2019, 2018),
)

ALLFOLD_DATASET_SLUG = "wfd-wsts-allfold-hdf5-v1"
FOLD0_TRAINVAL_DATASET_SLUG = "wfd-wsts-fold0-trainval-hdf5-v1"
ENSEMBLE_CHECKPOINT_V2 = "wfd-wsts-ensemble-checkpoints-v2"


def official_fold_row(fold_id: int) -> dict[str, Any]:
    if fold_id < 0 or fold_id >= len(OFFICIAL_YEAR_FOLDS):
        raise ValueError(f"fold_id must be 0..11, got {fold_id}")
    train_a, train_b, val_year, test_year = OFFICIAL_YEAR_FOLDS[fold_id]
    return {
        "fold_id": fold_id,
        "train_years": [train_a, train_b],
        "val_year": val_year,
        "test_year": test_year,
        "test_dataset_slug": fold_test_dataset_slug(fold_id),
    }


def fold_test_dataset_slug(fold_id: int) -> str:
    return f"wfd-wsts-fold{fold_id:02d}-test-hdf5-v1"


def all_test_dataset_slugs() -> tuple[str, ...]:
    return tuple(fold_test_dataset_slug(fold_id) for fold_id in range(12))


def metadata_fold0_selection_rejects_test(sources: object) -> bool:
    """True when a Fold-0 selection worker did not attach TEST or all-fold."""

    if not isinstance(sources, list) or not sources:
        return False
    test_slugs = set(all_test_dataset_slugs())
    for raw in sources:
        name = str(raw or "").rsplit("/", 1)[-1]
        if name == ALLFOLD_DATASET_SLUG or name in test_slugs:
            return False
    return True


def metadata_frozen_test_sources_valid(sources: object, *, fold_id: int) -> bool:
    """TEST-only eval: matching fold TEST HDF5 plus ensemble checkpoints. No all-fold."""

    if not isinstance(sources, list) or not sources:
        return False
    wanted_test = fold_test_dataset_slug(fold_id)
    saw_test = 0
    saw_ckpt = 0
    for raw in sources:
        source = str(raw or "").strip()
        if not source:
            return False
        name = source.rsplit("/", 1)[-1]
        if name == ALLFOLD_DATASET_SLUG:
            return False
        if name == FOLD0_TRAINVAL_DATASET_SLUG:
            return False
        if name == wanted_test:
            saw_test += 1
        elif name == ENSEMBLE_CHECKPOINT_V2:
            saw_ckpt += 1
        else:
            return False
    return saw_test == 1 and saw_ckpt == 1


def metadata_postfreeze_train_test_sources_valid(sources: object) -> bool:
    """Train-then-TEST after architecture freeze: Fold-0 trainval plus 2021 TEST year.

    Not all-fold. 2021 is present because folds 1-11 use it as train, val, or TEST.
    """

    if not isinstance(sources, list) or not sources:
        return False
    saw_trainval = 0
    saw_y2021 = 0
    for raw in sources:
        name = str(raw or "").rsplit("/", 1)[-1]
        if name == ALLFOLD_DATASET_SLUG:
            return False
        if name == FOLD0_TRAINVAL_DATASET_SLUG:
            saw_trainval += 1
        elif name == "wfd-wsts-fold00-test-hdf5-v1":
            saw_y2021 += 1
        elif name == ENSEMBLE_CHECKPOINT_V2:
            continue
        else:
            return False
    return saw_trainval == 1 and saw_y2021 == 1

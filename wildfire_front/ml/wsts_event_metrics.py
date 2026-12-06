"""Pixel-pooled AP and descriptive event summaries from the same predictions."""
import numpy as np
from sklearn.metrics import average_precision_score
from torch.utils.data import SequentialSampler


def ordered_event_id(loader, index, *, expected_year):
    if loader.batch_size != 1 or loader.drop_last or not isinstance(loader.sampler, SequentialSampler):
        raise ValueError("Event attribution requires sequential batch-size-one evaluation")
    year, name, _ = loader.dataset.find_image_index_from_dataset_index(index)
    if int(year) != expected_year or not isinstance(name, str) or not name:
        raise ValueError("Event identity does not match the evaluated year")
    return f"{int(year)}/{name}"


class EventAPAccumulator:
    def __init__(self):
        self.events = {}

    def add(self, event_id, probabilities, labels):
        probabilities = np.asarray(probabilities).reshape(-1)
        labels = np.asarray(labels).reshape(-1)
        if probabilities.size == 0 or probabilities.shape != labels.shape:
            raise ValueError("Event metrics need nonempty aligned pixels")
        if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError("Invalid event probabilities")
        if not np.all((labels == 0) | (labels == 1)):
            raise ValueError("Invalid event labels")
        predictions, targets = self.events.setdefault(event_id, ([], []))
        predictions.append(probabilities)
        targets.append(labels)

    def finish(self):
        if not self.events:
            raise ValueError("Cannot summarize empty evaluation")
        rows, predictions, targets = {}, [], []
        for event_id, (parts_p, parts_y) in sorted(self.events.items()):
            probability, label = np.concatenate(parts_p), np.concatenate(parts_y)
            positives = int(label.sum())
            rows[event_id] = {
                "pixels": int(label.size), "positive_pixels": positives,
                "average_precision": float(average_precision_score(label, probability)) if positives else None,
                "brier_score": float(np.mean((probability - label) ** 2)),
            }
            predictions.append(probability)
            targets.append(label)
        probability, label = np.concatenate(predictions), np.concatenate(targets)
        if not np.any(label == 1):
            raise ValueError("Evaluation has no positive pixels; AP is undefined")
        defined = [r["average_precision"] for r in rows.values() if r["average_precision"] is not None]
        return {
            "schema": "wfd_event_ap_v1", "pixels": int(label.size),
            "micro_average_precision": float(average_precision_score(label, probability)),
            "event_macro_average_precision": float(np.mean(defined)),
            "events_with_defined_ap": len(defined), "per_event": rows,
            "selection_metric": "micro_average_precision",
            "macro_ap_excludes_no_positive_events": True,
            "uncertainty_interval_computed": False,
        }

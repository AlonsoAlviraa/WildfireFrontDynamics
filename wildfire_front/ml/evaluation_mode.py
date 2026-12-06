"""Evaluation that restores every module's prior training flag, even on errors."""
from functools import wraps


def preserve_training_mode(function):
    @wraps(function)
    def evaluate(model, *args, **kwargs):
        states = [(module, module.training) for module in model.modules()]
        try:
            model.eval()
            return function(model, *args, **kwargs)
        finally:
            # Preserve deliberately frozen submodules as well as the root mode.
            for module, training in states:
                module.training = training
    return evaluate

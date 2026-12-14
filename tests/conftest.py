"""Shared pytest fixtures."""

import pytest


@pytest.fixture(scope="session")
def sample_py_code() -> str:
    return '''
"""Test module."""

class Trainer:
    """Handles model training."""

    def __init__(self, lr: float = 1e-3) -> None:
        self.lr = lr

    def fit(self, model, data):
        """Fit the model to data."""
        for batch in data:
            self._step(model, batch)

    def _step(self, model, batch):
        output = model(batch)
        return output


def evaluate(model, dataset):
    """Evaluate model performance."""
    results = []
    for item in dataset:
        pred = model(item)
        results.append(pred)
    return results
'''

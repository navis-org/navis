import navis
import pytest


@pytest.fixture(scope="module")
def with_connectors():
    """Neurons in microns for SynBLAST (which needs connectors, not points)."""
    return navis.example_neurons(n=4, kind="skeleton") / 1000

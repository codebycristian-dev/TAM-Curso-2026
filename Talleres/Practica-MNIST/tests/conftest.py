"""Fixtures compartidas por los tests de la app."""

import pytest

from tam_mnist.comparacion import (
    NOMBRE_CONVOLUCIONAL,
    NOMBRE_DENSA,
    build_conv_network,
    build_dense_network,
    save_network,
)
from tam_mnist.modelo import build_model, save_artifact


@pytest.fixture
def model_directory(tmp_path, monkeypatch):
    """Aísla los artefactos de cada test en un directorio temporal."""
    monkeypatch.setenv("TAM_MNIST_MODEL_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def trained_artifact(model_directory):
    """Artefacto de la red densa del cuaderno, con métricas verosímiles."""
    return save_artifact(
        build_model(),
        {"test_accuracy": 0.97, "test_loss": 0.1, "epochs": 5},
        model_directory,
    )


@pytest.fixture
def comparison_networks(model_directory):
    """Las dos redes de clase sin entrenar: alcanza para que las vistas se dibujen."""
    save_network(NOMBRE_DENSA, build_dense_network(), {"test_accuracy": 0.5}, model_directory)
    save_network(
        NOMBRE_CONVOLUCIONAL, build_conv_network(), {"test_accuracy": 0.5}, model_directory
    )
    return model_directory

"""Tests for experiment configuration management."""

import pytest
import yaml

from metagenomes_simulation.config import load_params, validate_params


@pytest.fixture
def config():
    """Provide a valid experiment configuration."""
    config_test = {
        "baseline_parameters": {
            "n_sample": 100,
            "n_factors": 5,
        },
        "sweep_parameters": {
            "n_sample": [50, 100, 200],
            "n_factors": [3, 5, 7],
        },
        "n_iterations": 10,
        "starting_seed": 1234,
    }
    return config_test


# -----------------------------------------
# TEST load_params
# -----------------------------------------
def test_load_params(tmp_path, config):
    """Test the loading of a valid YAML configuration.

    GIVEN: a YAML file containing a valid experiment configuration
    WHEN: I load the configuration file
    THEN: the loaded parameters match the original configuration
    """
    path = tmp_path / "config.yaml"

    with open(path, "w", encoding="utf-8") as file:
        yaml.safe_dump(config, file)

    assert load_params(path) == config


# -----------------------------------------
# TEST validate_params
# -----------------------------------------


def test_validate_params_valid(config):
    """Test the acceptance of a valid configuration.

    GIVEN: a valid experiment configuration
    WHEN: I validate the configuration
    THEN: no exception is raised
    """
    validate_params(config)


@pytest.mark.parametrize(
    "key",
    [
        "baseline_parameters",
        "sweep_parameters",
        "n_iterations",
        "starting_seed",
    ],
)
def test_validate_params_missing_key(config, key):
    """Test the rejection of missing configuration keys.

    GIVEN: an experiment configuration with a missing required key
    WHEN: I validate the configuration
    THEN: a ValueError is raised
    """
    del config[key]

    with pytest.raises(ValueError):
        validate_params(config)


@pytest.mark.parametrize(
    "key, value",
    [
        ("baseline_parameters", {}),
        ("baseline_parameters", []),
        ("sweep_parameters", {}),
        ("sweep_parameters", []),
        ("sweep_parameters", {"unknown": [10, 20]}),
        ("sweep_parameters", {"n_sample": []}),
        ("sweep_parameters", {"n_sample": 100}),
        ("n_iterations", 0),
        ("n_iterations", -1),
        ("n_iterations", 1.5),
        ("n_iterations", True),
        ("starting_seed", -1),
        ("starting_seed", 1.5),
        ("starting_seed", True),
    ],
)
def test_validate_params_invalid(config, key, value):
    """Test the rejection of invalid configuration values.

    GIVEN: an experiment configuration with an invalid parameter
    WHEN: I validate the configuration
    THEN: a ValueError is raised
    """
    config[key] = value

    with pytest.raises(ValueError):
        validate_params(config)

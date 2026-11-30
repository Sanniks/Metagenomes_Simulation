"""Load experiment configurations from YAML files."""

import yaml


def validate_params(parameters):
    """Validate the experiment configuration.

    Args:
        parameters (dict): Experiment configuration.

    Raises:
        `ValueError`: If the configuration is invalid.
    """
    required_keys = {
        "baseline_parameters",
        "sweep_parameters",
        "n_iterations",
        "starting_seed",
    }

    # Validate config file
    if not isinstance(parameters, dict):
        raise ValueError("Invalid configuration file.")

    # Validate dict keys
    missing_keys = required_keys - parameters.keys()
    if missing_keys:
        raise ValueError(f"Missing configuration keys: {missing_keys}")

    # Validate config file parameters
    baseline = parameters["baseline_parameters"]
    sweeps = parameters["sweep_parameters"]
    if not isinstance(baseline, dict) or not baseline:
        raise ValueError("Invalid baseline_parameters.")
    if not isinstance(sweeps, dict) or not sweeps:
        raise ValueError("Invalid sweep_parameters.")

    # Validate sweep parameter names
    for name, values in sweeps.items():
        if name not in baseline:
            raise ValueError(f"Unknown sweep parameter: {name}")
        if not isinstance(values, list) or not values:
            raise ValueError(f"Invalid sweep values for {name}.")

    # Validate n_iterations is a valid number
    n_iterations = parameters["n_iterations"]
    if type(n_iterations) is not int or n_iterations < 1:
        raise ValueError("n_iterations must be a positive integer.")

    # Validate starting_seed is a valid number
    starting_seed = parameters["starting_seed"]
    if type(starting_seed) is not int or starting_seed < 0:
        raise ValueError("starting_seed must be a non-negative integer.")


def load_params(path="config.yaml"):
    """Load experiment parameters from a YAML configuration file.

    Args:
        path (str or Path): Path to the YAML configuration file.

    Returns:
        dict: Experiment configuration.
    """
    with open(path, encoding="utf-8") as file:
        parameters = yaml.safe_load(file)

    validate_params(parameters)

    return parameters

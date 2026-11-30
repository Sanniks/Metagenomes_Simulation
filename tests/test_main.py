"""Tests for the command-line interface."""

import pytest
import yaml

from metagenomes_simulation.__main__ import main, parse_args, run_sweeps
from metagenomes_simulation.storage import Storage


@pytest.fixture
def config():
    """Provide a small experiment configuration."""
    config_test = {
        "baseline_parameters": {
            "community_blocks": [5, 5, 5],
            "n_factors": 2,
            "within_factor_density": 0.5,
            "between_factor_density": 0.02,
            "between_factor_strength": 0.3,
            "factor_strength_range": [0.5, 0.9],
            "negative_fraction": 0.2,
            "ensure_internal_factor": True,
            "n_sample": 20,
            "mean_abundance": 1,
            "var_abundance": 0.1,
            "taxa_var_abundance": 0.5,
            "sequencing_depth": 10000,
            "thresholds": [0.1, 0.3, 0.5],
            "threshold_mode": "positive",
            "binary_network": True,
            "community_algorithms": ["louvain"],
            "sparcc_threshold": 0.1,
            "sparcc_x_iter": 20,
            "sparcc_n_iter": 20,
        },
        "sweep_parameters": {
            "n_sample": [20, 30],
            "n_factors": [2, 3],
        },
        "n_iterations": 2,
        "starting_seed": 1234,
    }
    return config_test


# -----------------------------------------
# TEST parse_args
# -----------------------------------------


def test_parse_args_defaults():
    """Test the default command-line arguments.

    GIVEN: no command-line arguments
    WHEN: I parse the arguments
    THEN: the default values are returned
    """
    parser = parse_args()
    args = parser.parse_args([])

    assert args.config == "config.yaml"
    assert args.num_processes == 4
    assert args.output == "results"
    assert args.plot is False
    assert args.dpi == 100


def test_parse_args_custom():
    """Test custom command-line arguments.

    GIVEN: custom command-line arguments
    WHEN: I parse the arguments
    THEN: the provided values are returned
    """
    parser = parse_args()
    args = parser.parse_args(
        [
            "--config",
            "test.yaml",
            "--num-processes",
            "3",
            "-o",
            "output_test",
            "--plot",
            "--dpi",
            "20",
        ]
    )

    assert args.config == "test.yaml"
    assert args.num_processes == 3
    assert args.output == "output_test"
    assert args.plot is True
    assert args.dpi == 20


def test_parse_args_unknown():
    """Test the rejection of unknown arguments.

    GIVEN: an unknown command-line argument
    WHEN: I parse the arguments
    THEN: a SystemExit is raised
    """
    parser = parse_args()
    with pytest.raises(SystemExit):
        parser.parse_args(["--unkowncommand"])


# -----------------------------------------
# TEST run_sweeps
# -----------------------------------------


def test_run_sweeps(tmp_path, config):
    """Test the execution of independent parameter sweeps.

    GIVEN: a configuration containing multiple sweep parameters
    WHEN: I execute the parameter sweeps
    THEN: each sweep produces its own stored simulation results
    """
    run_sweeps(config, num_processes=1, output=tmp_path)

    for name, values in config["sweep_parameters"].items():

        # Verify it creates the result folder
        topic_path = tmp_path / name
        assert topic_path.is_dir()

        # Verify that only a single element
        # (timestamp folder) has been created
        paths = list(topic_path.iterdir())
        assert len(paths) == 1

        # Recover the data and see if it is the correct one
        storage = Storage.from_path(paths[0])
        assert storage.metadata["topic"] == name
        assert storage.metadata["description"] == f"Sweep of {name}"

        # Verify that there are as many simulations as
        # iteration * number of elements in the sweep
        assert len(storage.keys()) == (len(values) * config["n_iterations"])

        # Verify that there are all the values in the sweep
        for index, value in enumerate(values):
            for iteration in range(config["n_iterations"]):
                simulation_id = index * config["n_iterations"] + iteration

                result = storage.get(f"simulation_{simulation_id}")

                assert result["parameters"][name] == value


# -----------------------------------------
# TEST main
# -----------------------------------------


def test_main(tmp_path, config):
    """Test the execution of the command-line interface.

    GIVEN: a valid YAML configuration and command-line arguments
    WHEN: I execute the main function
    THEN: simulation results and figures are saved in the output directory
    """
    config_path = tmp_path / "config.yaml"
    output_path = tmp_path / "results"

    # write config
    with open(config_path, "w", encoding="utf-8") as file:
        yaml.safe_dump(config, file)

    # Execute main with new config and non default output
    main(
        [
            "--config",
            str(config_path),
            "--num-processes",
            "1",
            "--output",
            str(output_path),
            "--plot",
            "--dpi",
            "50",
        ]
    )
    assert output_path.is_dir()
    for name in config["sweep_parameters"]:
        topic_path = output_path / name

        assert topic_path.is_dir()

        paths = list(topic_path.iterdir())
        assert len(paths) == 1

        figures_path = paths[0] / "figures"

        assert figures_path.is_dir()
        assert (figures_path / "correlation" / "rmse.png").is_file()

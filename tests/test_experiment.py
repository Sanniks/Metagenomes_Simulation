"""Tests for simulation configuration and experiment execution."""

import numpy as np
import pandas as pd
import pytest
import yaml

from metagenomes_simulation.experiment import (
    build_experiment_grid,
    compute_ground_truth_diagnostics,
    concatenate_results,
    find_sweep_paths,
    load_sweep,
    run_parameter_sweep,
    run_simulation,
)
from metagenomes_simulation.network import (
    create_network_from_correlation_matrix,
)
from metagenomes_simulation.storage import Storage

parameters = {
    # Ground truth parameters
    "community_blocks": [5, 5],
    "n_factors": 3,
    "within_factor_density": 0.5,
    "between_factor_density": 0.02,
    "between_factor_strength": 0.3,
    "factor_strength_range": (0.5, 0.9),
    "negative_fraction": 0.2,
    "ensure_internal_factor": True,
    # Abundance parameters
    "n_sample": 50,
    "mean_abundance": 1.0,
    "var_abundance": 0.1,
    "taxa_var_abundance": 0.5,
    # Sequencing parameters
    "sequencing_depth": 1000,
    "sequencing_depth_log_variance": 0.3,
    # Analysis parameters
    "thresholds": np.array([0.1, 0.3, 0.5]),
    "threshold_mode": "positive",
    "binary_network": True,
    "community_algorithms": ("louvain",),
    # SparCC parameters
    "sparcc_threshold": 0.1,
    "sparcc_x_iter": 2,
    "sparcc_n_iter": 2,
    # Computational parameters
    "random_seed": 1234,
}


@pytest.fixture
def experiment_parameters():
    """Provide parameters for a small simulation experiment."""
    return {
        "baseline_parameters": parameters,
        "parameter_name": "n_sample",
        "parameter_values": [20, 30],
        "n_iterations": 2,
        "starting_seed": 1234,
    }


# -----------------------------------------
# TEST build_experiment_grid
# -----------------------------------------


def test_build_experiment_grid_size():
    """This tests the number of generated configurations.

    GIVEN: three parameter values and four repetitions
    WHEN: I build the experiment grid
    THEN: twelve simulation configurations are returned
    """
    configurations = build_experiment_grid(
        parameters,
        parameter_name="n_sample",
        parameter_values=[20, 50, 100],
        n_iterations=4,
    )

    assert len(configurations) == 12


def test_build_experiment_grid_parameter_values():
    """This tests the parameter values in the experiment grid.

    GIVEN: a set of sample sizes
    WHEN: I build the experiment grid
    THEN: every requested sample size is included
    """
    values = [20, 50, 100]

    configurations = build_experiment_grid(
        parameters,
        parameter_name="n_sample",
        parameter_values=values,
        n_iterations=3,
    )

    for value in values:
        count = 0
        for config in configurations:
            if config["n_sample"] == value:
                count += 1
        assert count == 3


def test_build_experiment_grid_reproducibility():
    """This tests the reproducibility of the experiment grid.

    GIVEN: identical experiment parameters and starting seeds
    WHEN: I build the experiment grid twice
    THEN: identical configurations are generated
    """
    configurations_1 = build_experiment_grid(
        parameters,
        "n_sample",
        [20, 50],
        n_iterations=3,
        starting_seed=1234,
    )

    configurations_2 = build_experiment_grid(
        parameters,
        "n_sample",
        [20, 50],
        n_iterations=3,
        starting_seed=1234,
    )

    assert len(configurations_1) == len(configurations_2)

    for config_1, config_2 in zip(
        configurations_1, configurations_2, strict=True
    ):
        assert config_1.keys() == config_2.keys()

        for key in config_1:
            np.testing.assert_equal(config_1[key], config_2[key])


def test_build_experiment_grid_invalid_parameter():
    """This tests the handling of unknown parameters.

    GIVEN: a parameter not present in the baseline configuration
    WHEN: I build the experiment grid
    THEN: a ValueError is raised
    """
    with pytest.raises(ValueError):
        build_experiment_grid(parameters, "invalid_parameter", [10, 20])


def test_build_experiment_grid_invalid_iterations():
    """This tests the validation of the number of repetitions.

    GIVEN: a non-positive number of repetitions
    WHEN: I build the experiment grid
    THEN: a ValueError is raised
    """
    with pytest.raises(ValueError):
        build_experiment_grid(parameters, "n_sample", [20, 50], n_iterations=0)
    with pytest.raises(ValueError):
        build_experiment_grid(
            parameters, "n_sample", [20, 50], n_iterations=-1
        )


# -----------------------------------------
# TEST compute_ground_truth_diagnostics
# -----------------------------------------


def test_compute_ground_truth_diagnostics():
    """Test the computation of ground-truth diagnostics.

    GIVEN: a known correlation matrix and its network
    WHEN: I compute the ground-truth diagnostics
    THEN: the expected metric values are returned
    """
    correlation = pd.DataFrame(
        [
            [1.0, 0.5, -0.25],
            [0.5, 1.0, 0.0],
            [-0.25, 0.0, 1.0],
        ],
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
    )

    network = create_network_from_correlation_matrix(
        correlation,
        threshold=1e-10,
        threshold_mode="positive",
        binary_network=True,
    )

    metrics = compute_ground_truth_diagnostics(correlation, network)

    assert metrics["ground_truth_correlation_rms"] == (
        pytest.approx(np.sqrt(0.3125 / 3))
    )
    assert metrics["ground_truth_correlation_mean"] == (
        pytest.approx(0.25 / 3)
    )
    assert metrics["ground_truth_correlation_mean_absolute"] == (
        pytest.approx(0.75 / 3)
    )
    assert metrics["ground_truth_negative_fraction"] == (pytest.approx(1 / 3))
    assert metrics["ground_truth_network_density"] == (pytest.approx(1 / 3))


# -----------------------------------------
# TEST run_simulation
# -----------------------------------------


@pytest.fixture(scope="module")
def simulation_result():
    """Run a simulation once to be used by other tests."""
    return run_simulation(parameters)


def test_run_simulation_expected_keys(simulation_result):
    """This tests the structure of the simulation results.

    GIVEN: a valid simulation configuration
    WHEN: I execute a simulation
    THEN: all expected results are returned
    """
    expected_keys = {
        "parameters",
        "error_values",
        "network_metrics",
        "community_metrics",
        "simulation_metrics",
    }

    assert set(simulation_result) == expected_keys


def test_run_simulation_metrics(simulation_result):
    """This tests the returned metrics.

    GIVEN: a completed simulation
    WHEN: I retrieve the metrics
    THEN: non-empty dataframes are returned
    """
    for key in [
        "error_values",
        "network_metrics",
        "community_metrics",
    ]:
        assert isinstance(simulation_result[key], pd.DataFrame)
        assert not simulation_result[key].empty


def test_run_simulation_summary_metrics(simulation_result):
    """This tests the summary statistics of a simulation.

    GIVEN: a completed simulation
    WHEN: I retrieve the summary metrics
    THEN: valid effective diversity and fallback values are returned
    """
    tol = 1e-10
    metrics = simulation_result["simulation_metrics"]
    n_taxa = sum(parameters["community_blocks"])

    assert metrics["n_otu"] == n_taxa

    for key in ["n_eff_ground_truth_mean", "n_eff_observed_mean"]:
        assert 1 - tol <= metrics[key] <= n_taxa + tol

    for key in ["n_eff_ground_truth_std", "n_eff_observed_std"]:
        assert np.isfinite(metrics[key])
        assert metrics[key] >= 0

    assert metrics["sparcc_n_iter"] == parameters["sparcc_n_iter"]

    assert 0 <= metrics["sparcc_fallback_count"] <= metrics["sparcc_n_iter"]


# -----------------------------------------
# TEST run_parameter_sweep
# -----------------------------------------


def test_run_parameter_sweep_without_concatenate():
    """This tests the parallel execution of a parameter sweep.

    GIVEN: two sample sizes and two repetitions
    WHEN: I execute a parallel parameter sweep without concatenation
    THEN: all simulation results are returned in the expected order
    """
    values = [20, 30]

    results = run_parameter_sweep(
        baseline_parameters=parameters,
        parameter_name="n_sample",
        parameter_values=values,
        n_iterations=2,
        starting_seed=1234,
        num_processes=2,
        concatenate=False,
    )

    expected = build_experiment_grid(
        parameters,
        "n_sample",
        values,
        n_iterations=2,
        starting_seed=1234,
    )

    assert isinstance(results, list)
    assert len(results) == 4

    for result, config in zip(results, expected, strict=True):
        assert Storage._parameters_equal(result["parameters"], config)


def test_run_parameter_sweep_with_concatenate():
    """This tests the parallel execution of a parameter sweep.

    GIVEN: two parameter values and two repetitions
    WHEN: I execute a parallel parameter sweep
    THEN: all four simulation results are returned
    """
    values = [20, 30]

    results = run_parameter_sweep(
        baseline_parameters=parameters,
        parameter_name="n_sample",
        parameter_values=values,
        n_iterations=2,
        starting_seed=1234,
        num_processes=2,
    )

    simulation_metrics = results["simulation_metrics"]

    assert len(simulation_metrics) == 4

    for value in values:
        count = 0

        for n_sample in simulation_metrics["n_sample"]:
            if n_sample == value:
                count += 1

        assert count == 2


def test_run_parameter_sweep_with_storage(tmp_path, experiment_parameters):
    """Test the storage of individual simulation results.

    GIVEN: an experiment with four simulation configurations
    WHEN: I execute the parameter sweep with storage
    THEN: all individual simulation results are saved
    """
    storage = Storage(
        topic="test_experiment",
        parameters=experiment_parameters,
        root=tmp_path,
    )

    results = run_parameter_sweep(
        **experiment_parameters,
        num_processes=2,
        concatenate=False,
        storage=storage,
    )

    assert len(results) == 4
    assert len(storage.keys()) == 4

    for index, result in enumerate(results):
        key = f"simulation_{index}"

        assert storage.exists(key)

        saved = storage.load_key(key)

        assert Storage._parameters_equal(
            saved["parameters"], result["parameters"]
        )

        for metric in [
            "error_values",
            "network_metrics",
            "community_metrics",
        ]:
            pd.testing.assert_frame_equal(saved[metric], result[metric])


def test_run_parameter_sweep_resume(tmp_path, experiment_parameters):
    """Test the recovery of a partially completed experiment.

    GIVEN: an experiment with one completed simulation
    WHEN: I resume the parameter sweep
    THEN: the saved result is reused and missing results are computed
    """
    storage = Storage(
        topic="test_experiment",
        parameters=experiment_parameters,
        root=tmp_path,
    )

    configurations = build_experiment_grid(**experiment_parameters)

    # Save the first simulation
    first_result = run_simulation(configurations[0])
    storage.save("simulation_0", first_result)

    assert len(storage.keys()) == 1

    # Resume the experiment
    results = run_parameter_sweep(
        **experiment_parameters,
        num_processes=2,
        concatenate=False,
        storage=storage,
    )

    assert len(results) == len(configurations)
    assert len(storage.keys()) == len(configurations)

    # Verify that the cached result is preserved
    for key in [
        "error_values",
        "network_metrics",
        "community_metrics",
    ]:
        pd.testing.assert_frame_equal(results[0][key], first_result[key])

    # Verify that configuration order is preserved
    for result, configuration in zip(results, configurations, strict=True):
        assert Storage._parameters_equal(result["parameters"], configuration)


def test_run_parameter_sweep_incompatible_storage(
    tmp_path, experiment_parameters
):
    """Test the rejection of incompatible storage parameters.

    GIVEN: a storage checkpoint with different experiment parameters
    WHEN: I execute a parameter sweep using that checkpoint
    THEN: a ValueError is raised
    """
    storage = Storage(
        topic="test_experiment",
        parameters=experiment_parameters,
        root=tmp_path,
    )

    different_parameters = {
        **experiment_parameters,
        "n_iterations": 5,
    }

    with pytest.raises(ValueError, match="Storage parameters"):
        run_parameter_sweep(
            **different_parameters,
            storage=storage,
        )


# -----------------------------------------
# TEST concatenate_results
# -----------------------------------------


def test_concatenate_results_work_correctly():
    """This tests that simulation results are concatenated correctly.

    GIVEN: the results of two simulations with different parameters
    WHEN: I concatenate the results
    THEN: each dataframe contains the results of both simulations
        and their corresponding identifiers
    """
    results = [
        {
            "parameters": {
                "random_seed": 123,
                "n_sample": 20,
            },
            "error_values": pd.DataFrame({"error": [0.1, 0.2]}),
            "network_metrics": pd.DataFrame({"f1": [0.8, 0.9]}),
            "community_metrics": pd.DataFrame({"ari": [0.6, 0.7]}),
            "simulation_metrics": {"n_eff": 10},
        },
        {
            "parameters": {
                "random_seed": 456,
                "n_sample": 30,
            },
            "error_values": pd.DataFrame({"error": [0.3, 0.4]}),
            "network_metrics": pd.DataFrame({"f1": [0.5, 0.6]}),
            "community_metrics": pd.DataFrame({"ari": [0.8, 0.9]}),
            "simulation_metrics": {"n_eff": 15},
        },
    ]

    concatenated = concatenate_results(results)

    expected_error_values = pd.DataFrame(
        {
            "error": [0.1, 0.2, 0.3, 0.4],
            "simulation_id": [0, 0, 1, 1],
            "random_seed": [123, 123, 456, 456],
        }
    )

    expected_network_metrics = pd.DataFrame(
        {
            "f1": [0.8, 0.9, 0.5, 0.6],
            "simulation_id": [0, 0, 1, 1],
            "random_seed": [123, 123, 456, 456],
        }
    )

    expected_community_metrics = pd.DataFrame(
        {
            "ari": [0.6, 0.7, 0.8, 0.9],
            "simulation_id": [0, 0, 1, 1],
            "random_seed": [123, 123, 456, 456],
        }
    )

    expected_simulation_metrics = pd.DataFrame(
        {
            "simulation_id": [0, 1],
            "random_seed": [123, 456],
            "n_sample": [20, 30],
            "n_eff": [10, 15],
        }
    )

    pd.testing.assert_frame_equal(
        concatenated["error_values"], expected_error_values
    )

    pd.testing.assert_frame_equal(
        concatenated["network_metrics"], expected_network_metrics
    )

    pd.testing.assert_frame_equal(
        concatenated["community_metrics"], expected_community_metrics
    )

    pd.testing.assert_frame_equal(
        concatenated["simulation_metrics"], expected_simulation_metrics
    )


# -----------------------------------------
# TEST load_sweep
# -----------------------------------------


def test_load_sweep(tmp_path):
    """Test loading simulation results from a checkpoint.

    GIVEN: a checkpoint containing simulation results
    WHEN: I load the parameter sweep
    THEN: the concatenated results are returned
    """
    storage = Storage(
        topic="test_sweep",
        parameters={"n_sample": 100},
        root=tmp_path,
    )

    for i in range(2):
        result = {
            "parameters": {"random_seed": i},
            "error_values": pd.DataFrame({"nrmse": [0.2]}),
            "network_metrics": pd.DataFrame({"f1": [0.6]}),
            "community_metrics": pd.DataFrame({"ari": [0.8]}),
            "simulation_metrics": {"n_otu": 100},
        }
        storage.save(f"simulation_{i}", result)

    results = load_sweep(storage.path)

    assert len(results["error_values"]) == 2
    assert len(results["network_metrics"]) == 2
    assert len(results["community_metrics"]) == 2
    assert len(results["simulation_metrics"]) == 2


# -----------------------------------------
# TEST find_sweep_paths
# -----------------------------------------


@pytest.fixture
def sweep_config(tmp_path):
    """Provide a small sweep configuration and its YAML file."""
    config = {
        "baseline_parameters": {"n_sample": 100},
        "sweep_parameters": {"n_sample": [20, 50]},
        "n_iterations": 1,
        "starting_seed": 1234,
    }

    config_path = tmp_path / "config.yaml"

    with open(config_path, "w", encoding="utf-8") as file:
        yaml.safe_dump(config, file)

    parameters = {
        "baseline_parameters": config["baseline_parameters"],
        "parameter_name": "n_sample",
        "parameter_values": [20, 50],
        "n_iterations": 1,
        "starting_seed": 1234,
    }

    return config_path, parameters


def test_find_sweep_paths(tmp_path, sweep_config):
    """Test the search for completed simulation sweeps.

    GIVEN: two completed checkpoints with different configurations
    WHEN: I search for the sweep
    THEN: only the matching checkpoint directory is returned
    """
    config_path, parameters = sweep_config

    storage = Storage(
        topic="n_sample",
        parameters=parameters,
        root=tmp_path,
    )

    storage.save("simulation_0", {})
    storage.save("simulation_1", {})

    different_storage = Storage(
        topic="n_sample",
        parameters={**parameters, "starting_seed": 4321},
        root=tmp_path,
    )

    different_storage.save("simulation_0", {})
    different_storage.save("simulation_1", {})

    paths = find_sweep_paths(config_path, root=tmp_path)

    assert paths == {"n_sample": storage.path.name}


def test_find_sweep_paths_incomplete(tmp_path, sweep_config):
    """Test the rejection of incomplete checkpoints.

    GIVEN: a partially completed checkpoint
    WHEN: I search for the sweep
    THEN: a FileNotFoundError is raised
    """
    config_path, parameters = sweep_config

    storage = Storage(
        topic="n_sample",
        parameters=parameters,
        root=tmp_path,
    )

    storage.save("simulation_0", {})

    with pytest.raises(FileNotFoundError):
        find_sweep_paths(config_path, root=tmp_path)

    storage.save("simulation_2", {})

    with pytest.raises(FileNotFoundError):
        find_sweep_paths(config_path, root=tmp_path)


def test_find_sweep_paths_multiple_matches(tmp_path, sweep_config):
    """Test the handling of multiple matching checkpoints.

    GIVEN: two completed checkpoints with identical parameters
    WHEN: I search for the sweep
    THEN: a ValueError is raised
    """
    config_path, parameters = sweep_config

    for _ in range(2):
        storage = Storage(
            topic="n_sample",
            parameters=parameters,
            root=tmp_path,
            force_new=True,
        )

        storage.save("simulation_0", {})
        storage.save("simulation_1", {})

    with pytest.raises(ValueError):
        find_sweep_paths(config_path, root=tmp_path)

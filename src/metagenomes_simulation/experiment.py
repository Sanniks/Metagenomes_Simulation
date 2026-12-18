"""Configure and execute parallel simulation experiments."""

from itertools import product
from pathlib import Path

import multiprocess
import numpy as np
import pandas as pd
from pathos.multiprocessing import ProcessingPool as Pool
from tqdm.auto import tqdm

from metagenomes_simulation.config import load_params
from metagenomes_simulation.network import network_density
from metagenomes_simulation.storage import Storage

multiprocess.set_start_method("spawn", force=True)

# --------------------------
# Experiment configuration
# --------------------------
def build_experiment_grid(
    baseline_parameters,
    parameter_name,
    parameter_values,
    n_iterations=10,
    starting_seed=1234,
):
    """Generate simulation configurations for a parameter sweep.

    Args:
        baseline_parameters (dict): Baseline simulation parameters.
        parameter_name (str): Name of the parameter to vary.
        parameter_values (list): Values of the selected parameter.
        n_iterations (int): Number of repetitions per configuration.
        starting_seed (int): Seed used to generate simulation seeds.

    Returns:
        list[dict]: Simulation parameter configurations.
    """
    if parameter_name not in baseline_parameters:
        raise ValueError("Unknown simulation parameter.")

    if n_iterations < 1:
        raise ValueError("n_iterations must be positive.")

    seed_sequence = np.random.SeedSequence(starting_seed)

    seeds = [
        int(rng.generate_state(1)[0])
        for rng in seed_sequence.spawn(n_iterations)
    ]

    configurations = []

    for value, seed in product(parameter_values, seeds):
        parameters = {
            **baseline_parameters,
            parameter_name: value,
            "random_seed": seed,
        }

        configurations.append(parameters)

    return configurations

# --------------------------
# Simulation execution
# --------------------------


def compute_ground_truth_diagnostics(
    correlation_ground_truth,
    ground_truth_network,
):
    """Compute diagnostic metrics of the ground truth.

    Args:
        correlation_ground_truth (pd.DataFrame): Ground-truth correlation
            matrix.
        ground_truth_network (ig.Graph): Ground-truth network.

    Returns:
        dict: Ground-truth correlation and network metrics.
    """
    matrix = correlation_ground_truth.to_numpy()

    # Extract unique off-diagonal correlations
    correlations = matrix[np.triu_indices_from(matrix, k=1)]

    return {
        "ground_truth_correlation_rms": np.sqrt(np.mean(correlations**2)),
        "ground_truth_correlation_mean": np.mean(correlations),
        "ground_truth_correlation_mean_absolute": np.mean(
            np.abs(correlations)
        ),
        "ground_truth_negative_fraction": np.mean(correlations < 0),
        "ground_truth_network_density": network_density(ground_truth_network),
    }


def run_simulation(parameters):
    """Execute a simulation and collect its scientific metrics.

    Args:
        parameters (dict): Simulation parameters.

    Returns:
        dict: Simulation parameters and comparison metrics.
    """
    import numpy as np

    from metagenomes_simulation.pipeline import simulate_metagenomes_pipeline

    results = simulate_metagenomes_pipeline(**parameters)
    depths = results["otus_raw_counts"].sum(axis=1)

    # Compute ground-truth diagnostics
    ground_truth_diagnostics = compute_ground_truth_diagnostics(
        results["correlation_ground_truth"],
        results["ground_truth_network"],
    )

    return {
        "parameters": parameters,
        "error_values": results["error_values"],
        "network_metrics": results["network_metrics"],
        "community_metrics": results["community_metrics"],
        "simulation_metrics": {
            "n_otu": sum(parameters["community_blocks"]),
            "n_eff_ground_truth_mean": np.mean(results["n_eff_ground_truth"]),
            "n_eff_ground_truth_std": np.std(results["n_eff_ground_truth"]),
            "n_eff_observed_mean": np.mean(results["n_eff_observed"]),
            "n_eff_observed_std": np.std(results["n_eff_observed"]),
            "sequencing_depth_mean": depths.mean(),
            "sequencing_depth_std": depths.std(),
            "sequencing_depth_cv": depths.std() / depths.mean(),
            "sparcc_fallback_count": results["sparcc_fallback_count"],
            "sparcc_n_iter": results["sparcc_n_iter"],
            **ground_truth_diagnostics,
        },
    }


def _run_indexed_simulation(configuration):
    """Execute a simulation while preserving its configuration index."""
    index, parameters = configuration

    return index, run_simulation(parameters)


def run_parameter_sweep(
    baseline_parameters,
    parameter_name,
    parameter_values,
    n_iterations=10,
    starting_seed=1234,
    num_processes=4,
    concatenate=True,
    storage=None,
):
    """Run a parameter sweep using parallel simulations.

    Args:
        baseline_parameters (dict): Baseline simulation parameters.
        parameter_name (str): Name of the parameter to vary.
        parameter_values (list): Values of the selected parameter.
        n_iterations (int): Number of repetitions per configuration.
        starting_seed (int): Seed used to generate simulation seeds.
        num_processes (int): Number of parallel worker processes.
        concatenate (bool): Concatenate individual simulation results.
            Defaults to True.
        storage (Storage or None): Checkpoint used to save and recover
            individual simulation results. Must correspond to the same
            experiment configuration. Defaults to None.

    Returns:
        dict[str, pd.DataFrame] or list[dict]: Concatenated or individual
            simulation results.
    """
    if storage is not None:
        experiment_parameters = {
            "baseline_parameters": baseline_parameters,
            "parameter_name": parameter_name,
            "parameter_values": parameter_values,
            "n_iterations": n_iterations,
            "starting_seed": starting_seed,
        }

        if not storage._parameters_equal(
            storage.metadata["parameters"],
            experiment_parameters,
        ):
            raise ValueError(
                "Storage parameters do not match experiment parameters."
            )

    configurations = build_experiment_grid(
        baseline_parameters,
        parameter_name,
        parameter_values,
        n_iterations,
        starting_seed,
    )

    results = {}
    pending = []

    # Recover completed simulations
    for index, parameters in enumerate(configurations):
        key = f"simulation_{index}"

        if storage is not None and storage.exists(key):
            results[index] = storage.load_key(key)
        else:
            pending.append((index, parameters))

    # Execute missing simulations
    if pending:
        with Pool(nodes=num_processes) as pool:
            for index, result in tqdm(
                pool.uimap(_run_indexed_simulation, pending),
                total=len(configurations),
                initial=len(results),
                desc=f"Sweep: {parameter_name}",
                unit="sim",
            ):
                results[index] = result

                if storage is not None:
                    storage.save(f"simulation_{index}", result)

    # Restore original configuration order
    results = [results[i] for i in range(len(configurations))]

    if concatenate:
        return concatenate_results(results)

    return results

# --------------------------
# Result collection and retrieval
# --------------------------

def concatenate_results(results):
    """Concatenate the results of multiple simulations.

    Args:
        results (list of dict): List of simulation results containing error
            values, network metrics, community metrics, and simulation
            metrics.

    Returns:
        dict: Dictionary containing the four concatenated DataFrames.
    """
    error_values = []
    network_metrics = []
    community_metrics = []
    simulation_metrics = []

    for simulation_id, result in enumerate(results):
        seed = result["parameters"]["random_seed"]

        error_values.append(
            result["error_values"].assign(
                simulation_id=simulation_id,
                random_seed=seed,
            )
        )

        network_metrics.append(
            result["network_metrics"].assign(
                simulation_id=simulation_id,
                random_seed=seed,
            )
        )

        community_metrics.append(
            result["community_metrics"].assign(
                simulation_id=simulation_id,
                random_seed=seed,
            )
        )

        simulation_metrics.append(
            {
                "simulation_id": simulation_id,
                **result["parameters"],
                **result["simulation_metrics"],
            }
        )

    return {
        "error_values": pd.concat(error_values, ignore_index=True),
        "network_metrics": pd.concat(network_metrics, ignore_index=True),
        "community_metrics": pd.concat(community_metrics, ignore_index=True),
        "simulation_metrics": pd.DataFrame(simulation_metrics),
    }


def find_sweep_paths(config_path, root="results"):
    """Find completed sweep checkpoints matching a configuration.

    Args:
        config_path (str or Path): Path to the YAML configuration.
        root (str or Path): Root directory containing experiment results.

    Returns:
        dict: Checkpoint directory names by experimental parameter.
    """
    config = load_params(config_path)
    sweep_paths = {}

    for parameter, values in config["sweep_parameters"].items():
        parameters = {
            "baseline_parameters": config["baseline_parameters"],
            "parameter_name": parameter,
            "parameter_values": values,
            "n_iterations": config["n_iterations"],
            "starting_seed": config["starting_seed"],
        }

        n_simulations = len(values) * config["n_iterations"]
        matches = []

        for path in (Path(root) / parameter).iterdir():
            if not (path / "metadata.pkl").is_file():
                continue

            storage = Storage.from_path(path)

            if not Storage._parameters_equal(
                storage.metadata["parameters"], parameters
            ):
                continue

            if len(storage.keys()) != n_simulations:
                continue

            if not all(
                storage.exists(f"simulation_{i}") for i in range(n_simulations)
            ):
                continue

            matches.append(path)

        if not matches:
            raise FileNotFoundError(
                f"No completed checkpoint found for {parameter}."
            )

        if len(matches) > 1:
            raise ValueError(
                f"Multiple matching checkpoints found for {parameter}: "
                f"{matches}"
            )

        sweep_paths[parameter] = matches[0].name

    return sweep_paths


def load_sweep(path):
    """Load and concatenate simulation results from a checkpoint."""
    checkpoint = Storage.from_path(path)
    data = checkpoint.load_all()["data"]

    results = []
    for i in range(len(data)):
        results.append(data[f"simulation_{i}"])

    return concatenate_results(results)

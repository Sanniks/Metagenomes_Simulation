import numpy as np

from itertools import product
from pathos.multiprocessing import ProcessingPool as Pool
from tqdm.auto import tqdm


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

    return {
        "parameters": parameters,
        "error_values": results["error_values"],
        "network_metrics": results["network_metrics"],
        "community_metrics": results["community_metrics"],
        "simulation_metrics": {
            "n_eff_ground_truth_mean": np.mean(results["n_eff_ground_truth"]),
            "n_eff_ground_truth_std": np.std(results["n_eff_ground_truth"]),
            "n_eff_observed_mean": np.mean(results["n_eff_observed"]),
            "n_eff_observed_std": np.std(results["n_eff_observed"]),
            "sparcc_fallback_count": results["sparcc_fallback_count"],
            "sparcc_n_iter": results["sparcc_n_iter"],
        },
    }


def run_parameter_sweep(
    baseline_parameters,
    parameter_name,
    parameter_values,
    n_iterations=10,
    starting_seed=1234,
    num_processes=4,
):
    """Run a parameter sweep using parallel simulations.

    Args:
        baseline_parameters (dict): Baseline simulation parameters.
        parameter_name (str): Name of the parameter to vary.
        parameter_values (list): Values of the selected parameter.
        n_iterations (int): Number of repetitions per configuration.
        starting_seed (int): Seed used to generate simulation seeds.
        num_processes (int): Number of parallel worker processes.

    Returns:
        list[dict]: Results of all simulations.
    """

    configurations = build_experiment_grid(
        baseline_parameters,
        parameter_name,
        parameter_values,
        n_iterations,
        starting_seed,
    )

    with Pool(nodes=num_processes) as pool:

        results = list(
            tqdm(
                pool.uimap(run_simulation, configurations),
                total=len(configurations),
                desc=f"Sweep: {parameter_name}",
                unit="sim",
            )
        )

    return results

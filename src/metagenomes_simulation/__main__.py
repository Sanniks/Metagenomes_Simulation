"""Command-line entry point for metagenomes_simulation."""

import argparse

import argcomplete

from metagenomes_simulation import __version__
from metagenomes_simulation.config import load_params
from metagenomes_simulation.experiment import run_parameter_sweep
from metagenomes_simulation.plot import plot_experiment
from metagenomes_simulation.storage import Storage


def parse_args():
    """Create the command-line argument parser.

    Returns:
        argparse.ArgumentParser: Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        prog="metagenomes_simulation",
        description="Simulate and analyze metagenomic correlation networks.",
    )

    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default="config.yaml",
        help="Path to the experiment configuration file.",
    )

    parser.add_argument(
        "--num-processes",
        "-n",
        type=int,
        default=4,
        help="Number of parallel worker processes.",
    )

    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="results",
        help="Root directory for experiment results.",
    )

    parser.add_argument(
        "--version",
        "-v",
        action="version",
        version=__version__,
    )

    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate plots after each parameter sweep.",
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=100,
        help="Resolution of the saved figures in dots per inch.",
    )

    argcomplete.autocomplete(parser)

    return parser


def run_sweeps(
    config, num_processes=4, output="results", plot_data=False, dpi=100
):
    """Execute independent parameter sweeps with checkpoint storage.

    Args:
    config (dict): Experiment configuration.
    num_processes (int): Number of parallel worker processes.
        Defaults to 4.
    output (str or Path): Root directory for experiment results.
        Defaults to "results".
    plot_data (bool): Generate and save figures after each sweep.
        Defaults to False.
    dpi (int): Resolution of the saved figures in dots per inch.
        Only used when plot_data is True. Defaults to 100.
    """
    # Concatenate simulation results only when plotting is required
    concatenate = plot_data

    for parameter_name, parameter_values in config["sweep_parameters"].items():

        experiment_parameters = {
            "baseline_parameters": config["baseline_parameters"],
            "parameter_name": parameter_name,
            "parameter_values": parameter_values,
            "n_iterations": config["n_iterations"],
            "starting_seed": config["starting_seed"],
        }

        storage = Storage(
            topic=parameter_name,
            description=f"Sweep of {parameter_name}",
            parameters=experiment_parameters,
            root=output,
        )

        results = run_parameter_sweep(
            **experiment_parameters,
            num_processes=num_processes,
            concatenate=concatenate,
            storage=storage,
        )
        if plot_data:
            plot_experiment(
                results,
                parameter_name,
                storage.path / "figures",
                dpi=dpi,
            )
        print(f"Results saved in: {storage.path}")


def main(argv=None):
    """Run the command-line interface."""
    parser = parse_args()
    args = parser.parse_args(argv)

    config = load_params(args.config)

    run_sweeps(
        config,
        num_processes=args.num_processes,
        output=args.output,
        plot_data=args.plot,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()

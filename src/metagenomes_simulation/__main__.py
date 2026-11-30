"""Command-line entry point for metagenomes_simulation."""

import argparse

import argcomplete

from metagenomes_simulation import __version__
from metagenomes_simulation.config import load_params
from metagenomes_simulation.experiment import run_parameter_sweep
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

    argcomplete.autocomplete(parser)

    return parser


def run_sweeps(config, num_processes=4, output="results"):
    """Execute independent parameter sweeps with checkpoint storage."""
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

        run_parameter_sweep(
            **experiment_parameters,
            num_processes=num_processes,
            concatenate=False,
            storage=storage,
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
    )


if __name__ == "__main__":
    main()

"""Command-line entry point for metagenomes_simulation."""

import argparse
import platform
import sys
from time import time as now

import argcomplete

from metagenomes_simulation import __version__
from metagenomes_simulation.config import load_params
from metagenomes_simulation.experiment import run_parameter_sweep
from metagenomes_simulation.plot import plot_experiment
from metagenomes_simulation.storage import Storage

__author__ = ["Carlo Mattia Lovecchio"]
__email__ = ["carlo.mattia02@gmail.com"]

RESET_COLOR_CODE = "\033[0m"
GREEN_COLOR_CODE = "\033[38;5;40m"
ORANGE_COLOR_CODE = "\033[38;5;208m"
VIOLET_COLOR_CODE = "\033[38;5;141m"
RED_COLOR_CODE = "\033[38;5;196m"
CRLF = "\r\x1b[K" if platform.system() != "Windows" else "\r\x1b[2K"

BANNER = r"""
        ██████   ██████           █████
    ░░██████ ██████           ░░███
    ░███░█████░███   ██████  ███████    ██████    ███████  ██████  ████████    ██████  █████████████    ██████   █████
    ░███░░███ ░███  ███░░███░░░███░    ░░░░░███  ███░░███ ███░░███░░███░░███  ███░░███░░███░░███░░███  ███░░███ ███░░
    ░███ ░░░  ░███ ░███████   ░███      ███████ ░███ ░███░███████  ░███ ░███ ░███ ░███ ░███ ░███ ░███ ░███████ ░░█████
    ░███      ░███ ░███░░░    ░███ ███ ███░░███ ░███ ░███░███░░░   ░███ ░███ ░███ ░███ ░███ ░███ ░███ ░███░░░   ░░░░███
    █████     █████░░██████   ░░█████ ░░████████░░███████░░██████  ████ █████░░██████  █████░███ █████░░██████  ██████
    ░░░░░     ░░░░░  ░░░░░░     ░░░░░   ░░░░░░░░  ░░░░░███ ░░░░░░  ░░░░ ░░░░░  ░░░░░░  ░░░░░ ░░░ ░░░░░  ░░░░░░  ░░░░░░
                                                ███ ░███
                                                ░░██████
                                                ░░░░░░
    █████████   ███                             ████             █████     ███
    ███░░░░░███ ░░░                             ░░███            ░░███     ░░░
    ░███    ░░░  ████  █████████████   █████ ████ ░███   ██████   ███████   ████   ██████  ████████
    ░░█████████ ░░███ ░░███░░███░░███ ░░███ ░███  ░███  ░░░░░███ ░░░███░   ░░███  ███░░███░░███░░███
    ░░░░░░░░███ ░███  ░███ ░███ ░███  ░███ ░███  ░███   ███████   ░███     ░███ ░███ ░███ ░███ ░███
    ███    ░███ ░███  ░███ ░███ ░███  ░███ ░███  ░███  ███░░███   ░███ ███ ░███ ░███ ░███ ░███ ░███
    ░░█████████  █████ █████░███ █████ ░░████████ █████░░████████  ░░█████  █████░░██████  ████ █████
    ░░░░░░░░░  ░░░░░ ░░░░░ ░░░ ░░░░░   ░░░░░░░░ ░░░░░  ░░░░░░░░    ░░░░░  ░░░░░  ░░░░░░  ░░░░ ░░░░░
"""  # noqa: E501


def parse_args():
    """Create the command-line argument parser.

    Returns:
        argparse.ArgumentParser: Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        prog="metagenomes_simulation",
        description=(
            "Simulate metagenomic sequencing data from a known "
            "ground-truth correlation structure and investigate "
            "the effects of data processing choices on correlation, "
            "network, and community reconstruction."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
        Examples:
        Run the default configuration:
            metagenomes_simulation

        Run experiments without confirmation:
            metagenomes_simulation -y

        Run experiments with automatic visualization:
            metagenomes_simulation --plot

        Run with eight parallel processes:
            metagenomes_simulation -n 8

        Run a custom experiment configuration:
            metagenomes_simulation -c custom.yaml -o results_custom

        Generate publication-quality figures:
            metagenomes_simulation --plot --dpi 300

        Completed simulations are automatically recovered from storage
        when the experiment configuration matches an existing experiment.
        """,
    )

    parser.add_argument(
        "--config",
        "-c",
        dest="config",
        type=str,
        required=False,
        default="config.yaml",
        help=(
            "Path to the YAML configuration file containing "
            "the baseline simulation parameters, parameter "
            "sweeps, number of iterations and starting seed. "
            "Default is config.yaml."
        ),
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

    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Force the recomputation of all simulations, "
            "overwriting previously stored results instead "
            "of recovering them from storage."
        ),
    )

    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Skip the experiment summary and confirmation prompt.",
    )
    argcomplete.autocomplete(parser)

    return parser


def run_sweeps(
    config,
    num_processes=4,
    output="results",
    plot_data=False,
    dpi=100,
    force=False,
):
    """Execute independent parameter sweeps with checkpoint storage.

    Args:
        config (dict): Experiment configuration.
        num_processes (int): Number of parallel worker processes. Defaults
            to 4.
        output (str or Path): Root directory for experiment results.
            Defaults to "results".
        plot_data (bool): Generate and save figures after each sweep.
            Defaults to False.
        dpi (int): Resolution of the saved figures in dots per inch. Only
            used when plot_data is True. Defaults to 100.
        force (bool): Create new experiment checkpoints instead of
            recovering existing ones. Defaults to False.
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
            force_new=force,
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


def display_experiment_summary(config, args):
    """Display the experiment configuration.

    Args:
        config (dict): Experiment configuration.
        args (argparse.Namespace): Command-line arguments.
    """
    print(f"\n{GREEN_COLOR_CODE}EXECUTION SETTINGS{RESET_COLOR_CODE}")

    print(f"{'Version':30} {__version__}")
    print(f"{'Configuration file':30} {args.config}")
    print(f"{'Output directory':30} {args.output}")
    print(f"{'Worker processes':30} {args.num_processes}")
    print(f"{'Generate plots':30} {args.plot}")
    print(f"{'force new experiment':30} {args.force}")

    if args.plot:
        print(f"{'Figure DPI':30} {args.dpi}")

    print(f"{'Starting seed':30} {config['starting_seed']}")
    print(f"{'Iterations':30} {config['n_iterations']}")

    print(f"\n{GREEN_COLOR_CODE}BASELINE PARAMETERS{RESET_COLOR_CODE}")

    for name, value in config["baseline_parameters"].items():
        print(f"{name:30} {value}")

    print(f"\n{GREEN_COLOR_CODE}PARAMETER SWEEPS{RESET_COLOR_CODE}")

    total_simulations = 0

    for name, values in config["sweep_parameters"].items():
        n_simulations = len(values) * config["n_iterations"]
        total_simulations += n_simulations

        print(f"{name:30} {values}")
        print(f"{'Number of simulations':30} {n_simulations}")
        print()

    print(f"{'Total simulations':30} {total_simulations}")
    if args.force:
        print(
            f"{ORANGE_COLOR_CODE}"
            "Warning! New experiments will be created. "
            "Existing results will be preserved. "
            "Remove --force to recover saved simulations."
            f"{RESET_COLOR_CODE}"
        )


def main(argv=None):
    """Run the command-line interface."""
    parser = parse_args()
    args = parser.parse_args(argv)
    print(
        f"{GREEN_COLOR_CODE}{BANNER}{RESET_COLOR_CODE}",
        file=sys.stdout,
        flush=True,
    )
    config = load_params(args.config)

    if not args.yes:
        display_experiment_summary(config, args)

        answer = input(
            f"\n{ORANGE_COLOR_CODE}"
            f"Proceed with the experiment? [y/N]: "
            f"{RESET_COLOR_CODE}"
        )

        if answer.strip().lower() not in ("y", "yes"):
            print("Experiment cancelled.")
            return

    tic = now()
    run_sweeps(
        config,
        num_processes=args.num_processes,
        output=args.output,
        plot_data=args.plot,
        dpi=args.dpi,
        force=args.force,
    )
    toc = now()
    print(
        f"{GREEN_COLOR_CODE}[DONE]{RESET_COLOR_CODE} "
        f"took {toc - tic:.2f} seconds.",
        flush=True,
    )


if __name__ == "__main__":
    main()

# Metagenomes Simulation

This project investigates how microbial correlation networks inferred from metagenomic sequencing data are affected by different data processing choices and analysis pipelines.

The main objective is to study biases introduced during the construction of microbial networks, considering data generation, preprocessing steps, normalization methods, correlation estimation, and threshold selection.

## Installation

Clone the repository:

```bash
git clone https://github.com/Sanniks/Metagenomes_Simulation.git
cd Metagenomes_Simulation
```

Install the package:

```bash
python -m pip install -e .
```

Python 3.12 or later is required.

## Command-Line Interface

The package provides a command-line interface for running independent parameter sweeps defined in a YAML configuration file.

To run the default experiment configuration:

```bash
metagenomes_simulation
```

To specify a custom configuration, the number of parallel processes, and the output directory:

```bash
metagenomes_simulation --config config.yaml --num-processes 4 --output results
```

To automatically generate figures after each parameter sweep:

```bash
metagenomes_simulation --plot
```

To specify the resolution of the generated figures:

```bash
metagenomes_simulation --plot --dpi 300
```

To display the available command-line options:

```bash
metagenomes_simulation --help
```

### Command-Line Options

Before starting the experiment, the CLI displays a summary of the execution settings, baseline parameters, parameter sweeps, and total number of simulations.

| Argument | Description | Default |
| --- | --- | --- |
| `--config`, `-c` | Path to the YAML configuration file | `config.yaml` |
| `--num-processes`, `-n` | Number of parallel worker processes | `4` |
| `--output`, `-o` | Root directory for experiment results | `results` |
| `--plot` | Generate and save experiment figures | Disabled |
| `--dpi` | Resolution of the saved figures | `100` |
| `--version`, `-v` | Display the installed package version | — |
| `--help`, `-h` | Display the available options | — |
| `--yes`, `-y` | Skip interactive experiment confirmation | Disabled |
| `--force` | Create new experiment checkpoints without reusing existing results | Disabled |

### Configuration File

The YAML configuration file defines the baseline simulation parameters, sweep parameters, number of iterations, and starting seed.

Example configuration:

```yaml
baseline_parameters:
  community_blocks: [50, 50, 50]
  n_factors: 5
  within_factor_density: 0.5
  between_factor_density: 0.02
  between_factor_strength: 0.3
  factor_strength_range: [0.5, 0.9]
  negative_fraction: 0.2
  ensure_internal_factor: true

  n_sample: 100
  mean_abundance: 1
  var_abundance: 0.1
  taxa_var_abundance: 0.5

  sequencing_depth: 10000

  threshold_mode: positive
  binary_network: true

  community_algorithms:
    - louvain
    - leiden
    - infomap
    - walktrap

  sparcc_threshold: 0.1
  sparcc_x_iter: 20
  sparcc_n_iter: 20

sweep_parameters:
  community_blocks:
    - [10, 10, 10]
    - [20, 20, 20]
    - [50, 50, 50]
    - [100, 100, 100]

  n_sample: [50, 100, 200, 500]
  n_factors: [1, 2, 3, 5, 10]
  sequencing_depth: [1000, 5000, 10000]

n_iterations: 10
starting_seed: 1234
```

Each parameter is swept independently while keeping the remaining parameters fixed at their baseline values.

Each parameter value is evaluated over multiple simulation iterations. The same set of generated random seeds is used across the values of each parameter sweep.

The dimensionality of the simulated microbial communities can be investigated by varying community_blocks. For this parameter sweep, results are visualized as a function of the total number of OTUs.

### Storage and Checkpointing

Simulation results are automatically stored in separate experiment directories, organized by the parameter being investigated.

Each experiment contains:

- Metadata describing the experiment and its parameters.
- Individual simulation results.
- Automatically generated figures, if requested.

Completed simulations are saved progressively. Interrupted experiments can be resumed by executing the same command with the same configuration and output directory.

Existing simulation results are recovered from storage, and only missing simulations are executed.
When multiple compatible checkpoints are available, the most recently updated experiment is recovered.
The `--force` option creates a new experiment directory while preserving previously saved results.

The output directory is organized as follows:

```text
results/
├── n_sample/
│   └── <timestamp>/
│       ├── metadata.pkl
│       ├── data/
│       │   ├── simulation_0.pkl
│       │   ├── simulation_1.pkl
│       │   └── ...
│       └── figures/
│           ├── correlation/
│           ├── network/
│           └── community/
├── n_factors/
└── sequencing_depth/
```

### Automatic Visualization

When the `--plot` option is enabled, figures are automatically generated after each parameter sweep.

The available visualizations are organized into four categories:

#### Ground-truth diagnostics

- Root mean square (RMS) of ground-truth correlations.
- Ground-truth network density.
- Fraction of negative ground-truth correlations.
- Effective number of OTUs in ground-truth and observed abundance compositions.

#### Correlation reconstruction

- Bias.
- Mean Absolute Error (MAE).
- Root Mean Square Error (RMSE).
- Normalized Root Mean Square Error (NRMSE).

#### Network reconstruction

- Reconstruction metrics as a function of the correlation threshold.
- Heatmaps across experimental parameter values and correlation thresholds.
- Maximum mean F1 score.
- Optimal correlation threshold maximizing the mean F1 score.
- F1 improvement over the complete-network baseline.

#### Community reconstruction

- Community reconstruction metrics as a function of the correlation threshold.
- Heatmaps for different community detection algorithms.

Where applicable, curves display the mean and standard deviation across simulation iterations. Optimal thresholds are selected by maximizing the mean F1 score across replicates.

Figures are saved in PNG format, with a configurable resolution.

## Project Goals

- Simulate realistic correlation matrices, considered as ground truth, from which we simulate the abundances.
- Simulate metagenomic sequencing with a Poisson-distributed sequencing depth.
- Construct correlation networks from abundance data.
- Study how the generation of the microbial abundances changes the metrics ( blocks, community edge density, sequencing depth, correlation intensity).
- Study how the creation of the correlation network from the simulated sequencing changes the metrics (Different types of normalization, different correlation coefficient calculation, different thresholds, different community detection algorithm).

## Metrics and Variables

### Data Generation

The synthetic ground-truth correlation matrix is generated using a latent-factor model.

The model produces structured correlations within and between microbial communities while ensuring that the resulting correlation matrix is positive definite.

#### Ground-Truth Parameters

| Parameter | Description |
| --- | --- |
| `community_blocks` | Number of OTUs belonging to each community. For example, `[15, 10]` represents two communities containing 15 and 10 OTUs. |
| `n_factors` | Number of latent factors associated with each community. |
| `within_factor_density` | Probability of an OTU being associated with a latent factor belonging to its own community. |
| `between_factor_density` | Probability of an OTU being associated with a latent factor belonging to another community. |
| `between_factor_strength` | Relative strength of associations with latent factors belonging to other communities. |
| `factor_strength_range` | Range controlling the contribution of latent factors to the variance of individual OTUs. |
| `negative_fraction` | Probability of assigning a negative sign to a factor loading. |
| `ensure_internal_factor` | Ensure that each OTU is associated with at least one latent factor belonging to its own community. |

#### Abundance and Sequencing Parameters

| Parameter | Description |
| --- | --- |
| `n_sample` | Number of simulated abundance samples. |
| `mean_abundance` | Mean parameter of the simulated log-abundance distribution. |
| `var_abundance` | Variance parameter of the simulated log-abundance distribution. |
| `taxa_var_abundance` | Variability of the underlying abundance levels across OTUs. |
| `sequencing_depth` | Expected total number of sequencing reads per sample. |

### Data Analysis

- Abundance normalization:
  - Absolute (raw sequencing counts)
  - Relative abundance (L1 normalization)
  - Centered log-ratio transformation (CLR)

- Correlation coefficient calculation method:
  - Pearson
  - Spearman
  - Kendall
  - SparCC

- Correlation threshold

- Community detection algorithm:
  - Louvain
  - Leiden
  - Infomap
  - Walktrap

### Metrics

Metrics are used to quantify how much the reconstructed networks are different from the starting correlation network.

- Correlation difference with ground truth:
  - Bias
  - Mean Absolute Error (MAE)
  - Root Mean Square Error (RMSE)

- Network reconstruction:
  - F1 Score
  - Jaccard Similarity
  - Precision
  - Recall

- Community reconstruction:
  - Adjusted Rand Index (ARI)
  - Normalized Mutual Information (NMI)
  - Variation of Information (VI)

#### Additional Simulation Diagnostics

- Effective dimensionality of ground-truth and observed abundance compositions
- SparCC fallback count
- SparCC iteration statistics

## Dataset

The main analyses are based on synthetic microbial abundance
data generated from a known ground-truth correlation matrix.

The repository also includes exploratory analysis of publicly
available real-world data from the study:

> **Longitudinal multi-omics of host–microbe dynamics in prediabetes**

## Technologies

The project is developed primarily in **Python** and makes use of scientific computing libraries such as:

- NumPy
- pandas
- SciPy
- Matplotlib
- Seaborn
- igraph
- leidenalg
- SparCC
- pathos
- tqdm

## Repository Structure

```text
data/           Input and processed datasets
notebooks/      Exploratory and reproducible analyses
src/            Python package source code
tests/          Unit and integration tests
docs/           Sphinx documentation
results/        Generated simulation results and figures
.github/        Continuous integration workflows
config.yaml     Default experiment configuration
pyproject.toml  Package and development configuration
```

### Package Structure

```text
src/metagenomes_simulation/
├── __main__.py       Command-line interface
├── config.py         Configuration loading and validation
├── generators.py     Synthetic data generation
├── normalization.py  Abundance normalization
├── network.py        Correlation and network construction
├── metrics.py        Reconstruction metrics
├── pipeline.py       Simulation pipeline
├── experiment.py     Parallel experiment execution
├── storage.py        Storage and checkpoint management
└── plot.py           Visualization of simulation results
```

## Testing

Install the development dependencies:

```bash
pip install -e ".[dev]"
```

Run the tests:

```bash
pytest
```

Measure test coverage:

```bash
pytest --cov=metagenomes_simulation --cov-report=term-missing --cov-report=html
```

Continuous integration is configured through GitHub Actions,
with automated testing on Python 3.12.

## Code Quality

The project uses Ruff for static code analysis and linting.

To check the source code and tests:

```bash
ruff check src/ tests/
```

To automatically fix supported linting issues:

```bash
ruff check src/ tests/ --fix
```

The project follows Google-style docstrings and uses a maximum line length of 79 characters.

## License

This project is licensed under the MIT License.

See [LICENCE.txt](LICENCE.txt) for details.

## References

- Fuschi, A.; Merlotti, A.; Tran, T.D.B.; Nguyen, H.; Weinstock, G.M.; Remondini, D. Correlation Measures in Metagenomic Data: The Blessing of Dimensionality. Appl. Sci. 2025, 15, 8602. <https://doi.org/10.3390/app15158602>

- Zhou, W., Sailani, M.R., Contrepois, K. et al. Longitudinal multi-omics of host–microbe dynamics in prediabetes. Nature 569, 663–671 (2019). <https://doi.org/10.1038/s41586-019-1236-x>

- Becsei Á, Fuschi A, Otani S, Kant R, Weinstein I, Alba P, Stéger J, Visontai D, Brinch C, de Graaf M, Schapendonk CME, Battisti A, De Cesare A, Oliveri C, Troja F, Sironen T, Vapalahti O, Pasquali F, Bányai K, Makó M, Pollner P, Merlotti A, Koopmans M, Csabai I, Remondini D, Aarestrup FM, Munk P. Time-series sewage metagenomics distinguishes seasonal, human-derived and environmental microbial communities potentially allowing source-attributed surveillance. Nat Commun. 2024 Aug 30;15(1):7551. doi: 10.1038/s41467-024-51957-8. Erratum in: Nat Commun. 2024 Oct 17;15(1):8953. doi: 10.1038/s41467-024-53282-6. PMID: 39215001; PMCID: PMC11364805.

- Friedman J, Alm EJ (2012) Inferring Correlation Networks from Genomic Survey Data. PLoS Comput Biol 8(9): e1002687. doi:10.1371/
journal.pcbi.1002687

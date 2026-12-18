# Metagenomes Simulation

How can we reconstruct a microbial community from sequencing data, and how
much does the reconstruction depend on the way we process those data?

This project provides a reproducible Python framework for simulating
microbial abundance and sequencing data, estimating correlations, constructing
networks, and identifying communities. It compares different analysis choices
using synthetic data with known structure and real 16S rRNA sequencing data.

## Motivation

### From microbial samples to correlation networks

16S rRNA sequencing is a technique used to study microbial communities without
sequencing the entire genome of each bacterium. A sequencing experiment
produces a table of read counts, with biological samples as rows and
operational taxonomic units (OTUs, groups of related microbial sequences) as
columns.

One goal of the analysis is to identify taxa whose abundances tend to vary
together across samples. These associations can be estimated with correlation
coefficients and represented as a network: each node corresponds to an OTU,
and an edge connects two OTUs when their estimated correlation satisfies a
chosen threshold. Groups of connected nodes may form communities.

However, a correlation network describes statistical associations. Its edges
do not by themselves establish biological interactions or causal relationships.

### Why are sequencing data difficult to analyze?

Samples generally contain different total numbers of sequencing reads. More
reads assigned to an OTU in one sample do not necessarily imply that the
corresponding microorganisms were more abundant.

Dividing each count by the total number of reads in its sample gives relative
abundances, but introduces a further constraint: the proportions must sum to
one. Such observations are known as **compositional data**.

Consider a simple example. Two taxa initially have 100 reads each, so both
represent 50% of the sample. In a second sample, the first taxon has 200 reads
and the second still has 100. Their relative abundances now become
approximately 67% and 33%.

![Raw counts and relative abundances for two taxa in two samples; taxon B has 100 reads in both but its proportion changes from 50% to 33%.](docs/images/compositionality.png)

*Illustrative example of the compositional constraint. The read count of
taxon B stays unchanged while its proportion changes.*

This dependence between components can contribute to correlations that do
not reflect the associations between the original absolute abundances. The
choice of normalization and correlation estimator is therefore part of the
scientific problem, rather than a purely technical preprocessing step.

## What does the code do?

For real sequencing data, the original abundances and community assignments
are generally unknown. To evaluate reconstruction methods against a known
reference, this project generates synthetic data in several steps:

1. **Generate a ground truth.** Assign OTUs to communities and build a
   correlation matrix using a latent-factor model. Taxa may share hidden
   factors within or across communities, representing a configurable pattern
   of statistical dependence.
2. **Simulate abundances and sequencing.** Generate absolute abundances
   across samples, then simulate read counts with sampling noise and variable
   sequencing depth.
3. **Normalize and estimate correlations.** Compare raw counts, relative
   abundances and centered log-ratio (CLR) transformations. Estimate
   correlations with Pearson, Spearman, Kendall and SparCC.
4. **Build networks and detect communities.** Vary correlation thresholds,
   edge weights and community detection algorithms.
5. **Evaluate reconstruction.** Compare estimated correlations, edges and
   community assignments against the known ground truth.

![Three synthetic correlation matrices for communities of 25, 50 and 75 OTUs with between-factor densities of 0, 0.02 and 0.2.](docs/images/latent_correlations.png)

*Example ground-truth matrices generated with the package. Rows and columns
represent OTUs, the black lines delimit the three planted communities, and
colors represent correlations between log-abundances. Each panel varies the
probability of linking an OTU to a factor outside its community, while
keeping the other generator parameters fixed.*

The framework allows one parameter at a time to be varied, including sample
size, sequencing depth, abundance variability, community size and the
structure of the latent-factor model. It also applies the same general
analysis techniques to real HMP2 sequencing data, where comparisons measure
agreement between estimators rather than accuracy against a known ground
truth.

These examples illustrate the input model and the compositional nature of
the data; they are not comparisons of estimator performance.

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

Python 3.12 is required.

## Python Usage

### Synthetic Data

Run a small simulation using the Python package:

```python
from metagenomes_simulation.pipeline import simulate_metagenomes_pipeline

results = simulate_metagenomes_pipeline(
    community_blocks=[10, 20, 30],
    n_sample=100,
    sequencing_depth=10000,
    sequencing_depth_log_variance=0.25,
    community_algorithms=("louvain",),
    random_seed=1234,
)

print(results["error_values"])
print(results["network_metrics"].head())
print(results["community_metrics"].head())
```

The results include simulated abundances and sequencing counts, ground-truth and reconstructed correlation matrices, networks, community partitions and reconstruction metrics.

### Real Data

The real-data pipeline accepts two pandas DataFrames: an OTU count table with samples as rows and OTUs as columns, and a metadata table containing a `SubjectID` column. The tables must share the same ordered sample index.

```python
import pandas as pd
from metagenomes_simulation.pipeline import analyze_metagenomes_pipeline

otu_df = pd.read_csv("path/to/otu_table.csv", index_col=0)
meta_df = pd.read_csv("path/to/metadata.csv", index_col=0)

results = analyze_metagenomes_pipeline(
    otu_df,
    meta_df,
    n_otu=100,
    threshold_mode="absolute",
    binary_network=True,
    reference="SparCC",
    random_seed=1234,
)

print(results["pairwise_rmse"])
print(results["density_jaccard"].head())
```

By default, the subject with the most samples is selected. Use `n_otu="all"` to analyze all OTUs.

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

The default configuration (`config.yaml`) is intended
for quick demonstration runs. To reproduce the complete
simulation experiments, use:

```bash
metagenomes_simulation --config config_full.yaml --plot
```

Example configuration (the lightweight `config.yaml`):

```yaml
# Experiment information

baseline_parameters:

  # Ground truth parameters
  community_blocks: [10, 20, 30]
  n_factors: 5
  within_factor_density: 0.5
  between_factor_density: 0.02
  between_factor_strength: 0.3
  factor_strength_range: [0.5, 0.9]
  negative_fraction: 0.2
  ensure_internal_factor: true

  # Absolute abundance parameters
  n_sample: 100
  mean_abundance: 1
  var_abundance: 0.1
  taxa_var_abundance: 0.5

  # Sequencing parameters
  sequencing_depth: 10000
  sequencing_depth_log_variance: 0.25

  # Network parameters
  threshold_mode: positive
  binary_network: true

  # Community detection parameters
  community_algorithms:
    - louvain

  # SparCC parameters
  sparcc_threshold: 0.1
  sparcc_x_iter: 20
  sparcc_n_iter: 20

sweep_parameters:

  n_factors: [1, 3, 5]
  within_factor_density: [0.1, 0.5, 0.9]
  n_sample: [50, 100, 200]
  sequencing_depth: [1000, 5000, 10000]
  sequencing_depth_log_variance: [0.0, 0.25, 1.0]

n_iterations: 3
starting_seed: 1234
```

Each parameter is swept independently while keeping the remaining parameters fixed at their baseline values. The full configuration uses three communities of 25, 50 and 75 OTUs and 30 repetitions per parameter value. The default configuration uses smaller communities and three repetitions.

Each parameter value is evaluated over multiple simulation iterations. The same set of generated random seeds is used across the values of each parameter sweep.

The dimensionality of the simulated microbial communities can be investigated by varying `community_blocks`. For this parameter sweep, results are visualized as a function of the total number of OTUs.

### Storage and Checkpointing

Results are saved in separate experiment directories for each parameter sweep, together with the experiment metadata and generated figures.

Simulations are saved as they finish. To resume an interrupted experiment, run the same command with the same configuration and output directory. Use `--force` to start a new experiment without reusing previous results. Checkpoints with different experiment parameters are stored separately, even under the same sweep directory. Checkpoint matching uses parameters rather than the implementation version, so use a new checkpoint after changing the simulation code. Only load trusted local pickle files.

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
│           ├── ground_truth/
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

## Metrics and Variables

### Data Generation

#### Correlation Matrix Generator

The ground-truth correlation matrix is generated using a latent factor model. Each OTU is associated with latent factors through a set of loadings. The standardized log-abundances are described by

$$
\mathbf{Z} = L\mathbf{F} + \boldsymbol{\epsilon},
$$

where $L$ is the loading matrix, $\mathbf{F}$ contains independent factors with unit variance, and $\boldsymbol{\epsilon}$ represents independent noise. The resulting correlation matrix is

$$
C = LL^T + \Psi, \qquad \Psi_{ii} = 1 - \sum_k L_{ik}^2.
$$

Each community has its own set of factors. Sharing factors generates correlations between OTUs, while external loadings introduce correlations between communities. The loadings are scaled to keep the matrix positive definite and its diagonal equal to one.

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

#### Absolute Abundance Simulator

Each OTU has a characteristic abundance $m_i$, drawn once and kept fixed across samples:

$$
\ln m_i \sim \mathcal{N}(\ln m_0, \sigma_{\mathrm{taxa}}^2).
$$

For each sample $s$, the log-abundances are drawn from a multivariate normal distribution:

$$
\mathbf{W}_s \sim \mathcal{N}(\boldsymbol{\mu}, \sigma^2 C),
\qquad \mu_i = \ln m_i.
$$

The absolute abundances are obtained as $X_{si}=\exp(W_{si})$. The ground-truth matrix $C$ describes Pearson correlations between log absolute abundances, rather than between sequencing counts.

#### Sequencing Simulation

For each sample, the sequencing depth $D_s$ is drawn from a Poisson
distribution. When the log-depth variance $v$ is nonzero, its rate varies
between samples according to a log-normal distribution with the specified
mean depth $\lambda$:

$$
\ln \lambda_s \sim \mathcal{N}(\ln \lambda - v/2, v),
\qquad D_s \sim \operatorname{Poisson}(\lambda_s).
$$

For $v=0$, all samples share the rate $\lambda$. Reads are assigned to OTUs
according to their relative abundances:

$$
p_{si} = \frac{X_{si}}{\sum_j X_{sj}},
\qquad \mathbf{Y}_s \sim \operatorname{Multinomial}(D_s, \mathbf{p}_s).
$$

This step introduces compositionality, sampling noise, and possible sampling
zeros into the simulated counts.

#### Abundance and Sequencing Parameters

| Parameter | Description |
| --- | --- |
| `n_sample` | Number of simulated abundance samples. |
| `mean_abundance` | Characteristic abundance scale $m_0$, defining the center of the between-OTU log-abundance distribution. |
| `var_abundance` | Log-abundance variance within each OTU across samples ($\sigma^2$). |
| `taxa_var_abundance` | Variance of characteristic log-abundances between OTUs ($\sigma_{\mathrm{taxa}}^2$). |
| `sequencing_depth` | Expected total number of sequencing reads per sample. |
| `sequencing_depth_log_variance` | Variance of the log Poisson rate across samples ($v$). |

### Data Analysis

#### Normalization Methods

Three representations of the sequencing counts are considered:

- **Raw counts:** unmodified observed counts, without correcting for sequencing depth.
- **Relative abundance (L1):** each count is divided by the total number of reads in its sample.
- **Centered log-ratio (CLR):** the logarithm of each component divided by the geometric mean of the composition:

$$
\operatorname{clr}(x_i)=\ln\left(\frac{x_i}{g(\mathbf{x})}\right),
\qquad g(\mathbf{x})=\left(\prod_{j=1}^{p}x_j\right)^{1/p}.
$$

Before applying CLR, zeros are handled using multiplicative replacement.

#### Correlation Estimators

- **Pearson:** measures the strength and direction of linear association.
- **Spearman:** applies Pearson correlation to the ranks of the observations.
- **Kendall:** measures rank association using concordant and discordant pairs, accounting for ties.
- **SparCC:** estimates correlations between log absolute abundances from compositional data, assuming that strong correlations are sparse.

Pearson, Spearman and Kendall are applied to each of the three data representations, giving nine combinations. SparCC is applied directly to raw counts as a tenth method.

#### Network Construction

Each correlation matrix is converted into an undirected network, with an OTU associated with each node. A threshold $t$ determines which edges are retained:

| Threshold mode | Edge selection rule |
| --- | --- |
| `positive` | $r_{ij} \geq t$ |
| `negative` | $r_{ij} \leq -t$ |
| `absolute` | $\lvert r_{ij}\rvert \geq t$ |

The default threshold sweep ranges from 0.01 to 0.99 in steps of 0.01.

Networks can be binary or weighted. In weighted networks, edges retain their correlation coefficients, and community detection uses their magnitudes.

#### Community Detection

Four community detection algorithms are supported:

- **Louvain:** modularity optimization.
- **Leiden:** modularity optimization with partition refinement.
- **Infomap:** community detection based on the description of random walks.
- **Walktrap:** community detection based on short random walks.

### Metrics

For simulated data, reconstructed correlations and networks are compared with the ground truth. Reconstructed community memberships are compared with the original community assignments used by the generator.

#### Correlation Reconstruction Metrics

The metrics are calculated using the upper triangular entries of the correlation matrices, excluding the diagonal, for the OTUs available in both matrices.

- Bias
- Mean Absolute Error (MAE)
- Root Mean Square Error (RMSE)
- Normalized Root Mean Square Error (NRMSE)

The NRMSE is defined as

$$
\mathrm{NRMSE} = \frac{\mathrm{RMSE}}{\sqrt{\frac{1}{M}\sum_{i<j}(C_{ij}^{\mathrm{GT}})^2}},
$$

where $M$ is the number of compared OTU pairs. An NRMSE of one corresponds to predicting zero for every correlation.

All estimators are compared with the same latent Pearson correlation matrix.

#### Network Reconstruction Metrics

The ground-truth network is obtained using a cutoff of $10^{-10}$ in the same threshold mode as the reconstructed networks. Edge reconstruction metrics compare the presence or absence of edges, independently of their weights and signs:

- Precision
- Recall
- F1 score
- Jaccard similarity

The F1 score is also compared with a complete-network baseline. For a ground-truth network of density $d_{\mathrm{GT}}$,

$$
F_1^{\mathrm{baseline}} = \frac{2d_{\mathrm{GT}}}{1+d_{\mathrm{GT}}},
\qquad \Delta F_1 = F_1-F_1^{\mathrm{baseline}}.
$$

#### Community Reconstruction Metrics

- Adjusted Rand Index (ARI)
- Normalized Mutual Information (NMI)
- Variation of Information (VI)

These metrics compare the reconstructed communities with the original community assignments.

#### Real-Data Comparison

When no ground truth is available, the pipeline compares the estimated correlation matrices, networks and community partitions rather than measuring reconstruction accuracy.

- Pairwise RMSE between estimated correlation matrices.
- Correlation mean, standard deviation and fraction of negative coefficients.
- Network density, average clustering, giant component fraction and modularity.
- Jaccard similarity and ARI relative to a selected reference method at equal thresholds.
- Jaccard similarity at equal network densities.

For the equal-density comparison, matrices are aligned to the same set of OTUs. Given $N$ common OTUs and a requested density $d$, each method retains the strongest eligible edges according to the selected threshold mode:

$$
k = \left\lfloor d\frac{N(N-1)}{2}\right\rfloor.
$$

The resulting edge sets are compared using Jaccard similarity, with $d/(2-d)$ as an approximate random-network baseline.

#### Additional Simulation Diagnostics

- Effective number of OTUs in ground-truth and observed abundance compositions, calculated as the exponential of Shannon entropy.
- SparCC fallback count.
- Number of SparCC correlation estimates.

## Dataset

The main analyses are based on synthetic microbial abundance data generated from a known ground-truth correlation matrix.

The repository also includes an analysis of publicly available 16S rRNA sequencing data from the HMP2 study:

> **Longitudinal multi-omics of host–microbe dynamics in prediabetes**

The analysis compares CLR–Pearson and SparCC networks for different numbers of OTUs, both at fixed correlation thresholds and at equal network densities. Taxonomic information is also used to study pairs of OTUs that remain in the same community across thresholds.

Unlike the simulations, this analysis measures agreement between methods rather than reconstruction accuracy.

## Notebooks

| Notebook | Purpose |
| --- | --- |
| `Visualize_raw_data.ipynb` | Explore the original HMP2 sequencing dataset. |
| `Simulation_example.ipynb` | Demonstrate a synthetic analysis pipeline. |
| `Real_data_analysis.ipynb` | Analyze HMP2 data and study taxonomic co-assignment. |
| `Estimator_agreement.ipynb` | Compare estimators on real and synthetic data, and save agreement results. |
| `Report_figures.ipynb` | Load saved checkpoints and regenerate report figures. |

Set the paths to local data and checkpoints as indicated in the notebooks.
Run the synthetic parameter sweeps through the CLI; the final report
notebook uses the saved results rather than rerunning the experiments.

## Technologies

The project is developed primarily in **Python** and makes use of scientific computing libraries such as:

- NumPy
- pandas
- SciPy
- pynetcor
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
notebooks/      Simulation examples and real-data analysis
src/            Python package source code
tests/          Unit and integration tests
docs/           Sphinx documentation
results/        Generated simulation results and figures
.github/        Continuous integration workflows
config.yaml     Default experiment configuration
config_full.yaml Complete experiment configuration
pyproject.toml  Package and development configuration
```

### Package Structure

```text
src/metagenomes_simulation/
├── __main__.py       Command-line interface
├── config.py         Configuration loading and validation
├── generators.py     Synthetic data generation
├── normalization.py  Abundance normalization
├── correlation.py    Correlation estimation
├── network.py        Network construction and comparison
├── communities.py    Community detection and comparison
├── raw_processing.py Real-data preprocessing
├── pipeline.py       Synthetic and real-data analysis pipelines
├── experiment.py     Parallel experiment execution
├── analysis.py       Statistical analysis of simulation results
├── storage.py        Storage and checkpoint management
├── plot.py           General visualization functions
└── report_plots.py   Report figure generation
```

## Testing

Install the development dependencies:

```bash
python -m pip install -e ".[dev]"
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

- Friedman J, Alm EJ (2012) Inferring Correlation Networks from Genomic Survey Data. PLoS Comput Biol 8(9): e1002687. <https://doi.org/10.1371/journal.pcbi.1002687>

- Aitchison, J. (1982). The Statistical Analysis of Compositional Data. Journal of the Royal Statistical Society: Series B, 44(2), 139–160. <https://doi.org/10.1111/j.2517-6161.1982.tb01195.x>

- Hubert, L.; Arabie, P. (1985). Comparing Partitions. Journal of Classification, 2, 193–218. <https://doi.org/10.1007/BF01908075>

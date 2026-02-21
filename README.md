# bac-nortia

Machine learning framework for bacterial phenotype prediction from microbial genetic variants.

Currently available models:
- XGBoost
- CatBoost
- LightGBM
- TabNet
- TabPFN

## Installation

Create a virtual environment and install using uv:

```bash
# Create virtual environment
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install without TabPFN support
uv pip install .

# Install with TabPFN support
uv pip install .[tabpfn]
```

When installing with TabPFN support, you'll need to accept the non-commercial TOS and provide an API key.

## Input Types

The package accepts several variant input types:

- `rtab`: Rtab format (gene presence/absence data)
- `vcf`: VCF format (variant calls)
- `panfeed`: PanFeed format (pan-genome data, which is essentially the same as Rtab format)
- `burden`: Burden analysis format (gene sets, which is a special case of VCF analysis)

Examples can be found in the `tests` directory.

## Configuration

Configuration can be provided either through:
1. Command-line arguments
2. YAML configuration files

Default configuration is located at `config/default.yaml`. You can create your own configuration file and specify it with `--config path/to/config.yaml`.

## Example Commands

### Training with Rtab data:
```bash
bac-nortia train \\
  --phenotype data.tsv \\
  --variant rtab:gene_presence_absence.Rtab \\
  --output-dir results_rtab
```

### Training with VCF data and custom parameters:
```bash
bac-nortia train \\
  --phenotype data.tsv \\
  --variant vcf:common.vcf.gz \\
  --model lightgbm \\
  --n-optuna-trials 100 \\
  --correlation-threshold 0.90 \\
  --output-dir results_lightgbm
```

### Training with PanFeed data:
```bash
bac-nortia train \\
  --phenotype data.tsv \\
  --variant panfeed:hashes_to_patterns.tsv \\
  --model catboost \\
  --output-dir results_panfeed
```

### Training with Burden analysis:
```bash
bac-nortia train \\
  --phenotype data.tsv \\
  --variant burden:rare.vcf.gz \\
  --regions regions.tsv \\
  --model tabnet \\
  --output-dir results_burden
```

### Making predictions with a trained model:
```bash
bac-nortia predict \\
  --model-path results_rtab/model \\
  --variant rtab:gene_presence_absence.Rtab \\
  --output predictions.tsv
```

## Feature Correlation Mechanism

The pipeline includes correlation filtering to remove highly correlated features. Features with correlation coefficients above the threshold (default 0.95) are clustered together, and redundant features are removed while preserving one representative from each cluster.

## Training and Prediction Pipeline

1. **Training**: Use `bac-nortia train` command with phenotype data and variant inputs
2. **Prediction**: Use `bac-nortia predict` command with a trained model and new variant data

The full pipeline includes data loading, preprocessing (filtering by allele frequency and correlation), model training with hyperparameter optimization, evaluation, and SHAP analysis for interpretability.

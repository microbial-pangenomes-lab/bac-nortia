# bac-nortia

Machine learning framework for bacterial phenotype prediction from microbial genetic variants.

## Available Models

| Model | Notes |
|-------|-------|
| XGBoost | Default; fast and robust |
| CatBoost | Good out-of-the-box performance |
| LightGBM | Fast gradient boosting |
| TabNet | Deep learning tabular model; **slow on large datasets, needs more testing at scale** |
| TabPFN | Transformer-based tabular model; **slow on large datasets, needs more testing at scale** |
| TabICL | Pretrained in-context transformer (TabICLv2); binary and continuous targets; uses the GPU when available; fitted on the `tabicl_max_features` most informative features; **SHAP is slow (KernelExplainer)** |

## Installation

Create a virtual environment and install using uv:

```bash
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install without TabPFN support
uv pip install .

# Install with TabPFN support
uv pip install .[tabpfn]

# Install with TabICL support
uv pip install .[tabicl]
```

### TabPFN setup

TabPFN downloads model weights (~400 MB) from HuggingFace Hub on first use. The weights are in a gated repository, so two one-time steps are required:

1. Accept the terms of use at https://huggingface.co/Prior-Labs/tabpfn_2_5
2. Authenticate with HuggingFace:
   ```bash
   hf auth login
   ```
   Alternatively, set `HF_TOKEN` to a HuggingFace read token.

### TabICL setup

TabICL (`tabicl>=2.2.0`) downloads the TabICLv2 checkpoint for the task type from HuggingFace Hub
(`jingang/TabICL`) on first use: `tabicl-classifier-v2-20260212.ckpt` for binary targets and
`tabicl-regressor-v2-20260212.ckpt` for continuous ones, ~110 MB each. The repository is not gated,
so no token is needed. Checkpoints are cached under `~/.cache/huggingface/hub`; set `HF_HOME` to use
another cache, for example one shared by cluster nodes without internet access.

TabICL keeps the whole training set in context, so memory grows with samples x features. Before
fitting, features are reduced to those with the highest mutual information with the phenotype
(`tabicl_max_features` in the config, default 500; Optuna tunes it between 50 and 500 unless
fixed). On a CUDA GPU (`--use-gpu`) it is much faster than on the CPU.

## Input Types

| Type | Description |
|------|-------------|
| `rtab` | Rtab format (gene presence/absence) |
| `vcf` | VCF format (variant calls) |
| `panfeed` | PanFeed format (pan-genome data; same structure as Rtab) |
| `burden` | Burden analysis format (gene sets; special case of VCF analysis) |

Variant inputs are specified as `TYPE:PATH`, e.g. `rtab:gene_presence_absence.Rtab`. The `--variant` flag is repeatable to combine multiple input files.

Examples can be found in the `tests/` directory.

## Configuration

Configuration can be provided through:
1. Command-line flags (documented below)
2. A YAML config file via `--config path/to/config.yaml`

The default configuration lives at `config/default.yaml`. CLI flags take precedence over the config file.

## CLI Reference

### `bac-nortia train`

Train a model for phenotype prediction.

#### Required

| Flag | Description |
|------|-------------|
| `--phenotype PATH` | Path to phenotype TSV file |
| `--variant TYPE:PATH` | Variant input as `TYPE:PATH` (repeatable). Types: `rtab`, `vcf`, `panfeed`, `burden` |

#### Data options

| Flag | Default | Description |
|------|---------|-------------|
| `--phenotype-column NAME` | last column | Column name in phenotype file to use as target |
| `--regions PATH` | — | Regions TSV for burden analysis (required when using `burden` input type) |
| `--clusters PATH` | — | TSV with `Sample` and `Cluster` columns; groups the split by lineage/ST so samples from the same cluster don't span train/val/test |
| `--stratify-split` / `--no-stratify-split` | on | Balance the phenotype classes across the splits (binary targets only). Independent of `--clusters` — see [Splitting](#splitting) |
| `--config PATH` | — | Path to YAML config file |
| `--save-variants` | off | Save the filtered variants matrix to disk and reload it on subsequent runs, skipping the filtering step |
| `--float-rtab` | off | Accept an Rtab variant file with float values (e.g. embeddings) instead of binary values |

#### Preprocessing

| Flag | Default | Description |
|------|---------|-------------|
| `--min-af FLOAT` | `0.01` | Minimum allele frequency filter |
| `--max-af FLOAT` | `0.99` | Maximum allele frequency filter |
| `--correlation-threshold FLOAT` | `0.95` | Pearson correlation threshold for feature clustering; features above this threshold are deduplicated |

#### Decision threshold (binary tasks)

| Flag | Default | Description |
|------|---------|-------------|
| `--threshold-strategy {val_mcc,fixed}` | `val_mcc` | `val_mcc` picks the probability cut-off that maximises MCC on the validation split; `fixed` always uses `--decision-threshold` |
| `--decision-threshold FLOAT` | `0.5` | Cut-off used by the `fixed` strategy, and whenever tuning is impossible (no probabilities, or a validation split holding a single class) |

On an imbalanced target a well-calibrated model puts its positives well below
0.5, so a fixed cut-off can predict a single class even when the ranking is
perfect. Tuning the cut-off on validation avoids that; the value used is written
to `metrics.tsv` and `training_metadata.json`, and `bac-nortia predict` reapplies
it.

#### Model

| Flag | Default | Description |
|------|---------|-------------|
| `--model NAME` | `xgboost` | Model to train. Choices: `xgboost`, `catboost`, `lightgbm`, `tabnet`, `tabpfn`, `tabicl` |
| `--n-optuna-trials INT` | `50` | Number of Optuna hyperparameter tuning trials |
| `--cv-folds INT` | `5` | Cross-validation folds used during tuning |
| `--random-seed INT` | — | Random seed for reproducibility (default: no seed) |
| `--model-params MODEL:KEY=VALUE` | — | Override or fix a model hyperparameter (repeatable). Value can be a scalar or a range `[min,max]` for Optuna tuning. Example: `xgboost:max_depth=6` or `lightgbm:num_leaves=[15,127]` |

#### SHAP analysis

| Flag | Default | Description |
|------|---------|-------------|
| `--shap-cluster-handling MODE` | `expand` | How correlated features appear in SHAP output. `representative`: only kept features. `expand`: propagate the representative's SHAP score to all dropped cluster members |
| `--shap-importance-threshold FLOAT` | — | Minimum SHAP importance value; features below this are excluded from the output (default: no threshold) |
| `--no-shap` | off | Skip SHAP analysis entirely |

#### Resources

| Flag | Default | Description |
|------|---------|-------------|
| `--n-jobs INT` | `8` | Number of parallel jobs (also the number of processes reading large uncompressed Rtab/panfeed files) |
| `--use-gpu` / `--no-use-gpu` | on (`config/default.yaml`) | Use a CUDA GPU where supported: correlation filtering (on the CPU when no GPU is found or it runs out of memory; same features and clusters either way), XGBoost, LightGBM, CatBoost, TabPFN and TabICL |

#### Output

| Flag | Default | Description |
|------|---------|-------------|
| `--output-dir PATH` | `results` | Directory to write all outputs |
| `--skip-test-split` | off | Skip the internal hold-out test split and use all provided data for training and validation; SHAP will run on the validation set instead |

---

### `bac-nortia predict`

Make predictions with a trained model on new variant data.

#### Required

| Flag | Description |
|------|-------------|
| `--model-path PATH` | Path to the trained model directory (the `model/` subfolder created by `train`) |
| `--variant TYPE:PATH` | Variant input as `TYPE:PATH` (repeatable). Same types as `train` |
| `--output PATH` | Path to save the predictions TSV |

#### Optional

| Flag | Default | Description |
|------|---------|-------------|
| `--regions PATH` | — | Regions TSV for burden analysis |
| `--allow-missing-variants` | off | Warn instead of crashing when the prediction dataset is missing variants seen during training |

## Example Commands

### Train on Rtab data
```bash
bac-nortia train \
  --phenotype data.tsv \
  --variant rtab:gene_presence_absence.Rtab \
  --output-dir results_rtab
```

### Train on VCF data with custom parameters
```bash
bac-nortia train \
  --phenotype data.tsv \
  --variant vcf:common.vcf.gz \
  --model lightgbm \
  --n-optuna-trials 100 \
  --correlation-threshold 0.90 \
  --output-dir results_lightgbm
```

### Train on PanFeed data
```bash
bac-nortia train \
  --phenotype data.tsv \
  --variant panfeed:hashes_to_patterns.tsv \
  --model catboost \
  --output-dir results_panfeed
```

### Train on Burden data
```bash
bac-nortia train \
  --phenotype data.tsv \
  --variant burden:rare.vcf.gz \
  --regions regions.tsv \
  --model tabnet \
  --output-dir results_burden
```

### Train with fixed and range hyperparameters
```bash
bac-nortia train \
  --phenotype data.tsv \
  --variant rtab:gene_presence_absence.Rtab \
  --model xgboost \
  --model-params xgboost:n_estimators=500 \
  --model-params xgboost:max_depth=[3,8] \
  --output-dir results_custom
```

### Train with TabICL
```bash
bac-nortia train \
  --phenotype data.tsv \
  --variant rtab:gene_presence_absence.Rtab \
  --model tabicl \
  --use-gpu \
  --model-params tabicl:max_features=[100,1000] \
  --model-params tabicl:n_estimators=8 \
  --output-dir results_tabicl
```
TabICL tunes two hyperparameters: `max_features` (features kept by mutual information, range 50-500
by default) and `n_estimators` (ensemble size, one of 4, 8, 16, 32 by default; a list in a config
file's `model_hyperparams` gives the choices). A fixed value skips tuning.

### Train using all data (no test split), grouped by cluster
```bash
bac-nortia train \
  --phenotype data.tsv \
  --variant rtab:gene_presence_absence.Rtab \
  --clusters clusters.tsv \
  --skip-test-split \
  --output-dir results_grouped
```

### Make predictions
```bash
bac-nortia predict \
  --model-path results_rtab/model \
  --variant rtab:gene_presence_absence.Rtab \
  --output predictions.tsv
```

## Pipeline Overview

### Training

1. Load phenotype and variant files
2. Align samples across all inputs
3. Filter variants by allele frequency (`--min-af` / `--max-af`)
4. Cluster and remove correlated features (`--correlation-threshold`)
5. Split into train / validation / test sets (see [Splitting](#splitting))
6. Tune hyperparameters with Optuna (`--n-optuna-trials`, `--cv-folds`)
7. Refit best model with early stopping on the validation set
8. Pick the decision threshold on the validation split (`--threshold-strategy`)
9. Evaluate on all splits; save predictions and confusion matrices
10. Compute SHAP feature importance (unless `--no-shap`)
11. Save model and training metadata

### Outputs

#### Predictions and metrics

**`predictions_{split}.tsv`** — produced for every split (`train`, `val`, `test`).

| Column | Description |
|--------|-------------|
| `sample` | Sample identifier |
| `y_true` | Ground-truth label or value |
| `y_pred` | Predicted label or value |
| `y_proba` | Predicted probability of the positive class (binary tasks only) |

**`confusion_matrix_{split}.png`** — 150 dpi PNG produced for every split (`train`, `val`, `test`) for binary classification tasks. The test split confusion matrix is omitted only when `--skip-test-split` is used.

**`metrics.tsv`** — long-format table with columns `split`, `metric`, `value`. A row exists for every (split, metric) combination.

*Binary classification metrics:* `accuracy`, `balanced_accuracy`, `f1`, `precision`, `recall`, `mcc`, `auc_roc`

*Continuous regression metrics:* `r2`, `rmse`, `mae`, `pearson_r`, `pearson_p`

For binary tasks a `model` / `decision_threshold` row records the cut-off the reported metrics were computed at.

**`best_params.tsv`** — single-row TSV containing the best hyperparameter values found by Optuna.

#### Feature importance and SHAP

**`shap_importance.tsv`** — raw per-feature importance computed from the test set (or validation set when `--skip-test-split` is used). SHAP values are computed with `TreeExplainer` for XGBoost, CatBoost, and LightGBM, and with `KernelExplainer` for TabNet, TabPFN and TabICL.

| Column | Description |
|--------|-------------|
| `feature` | Feature name |
| `mean_abs_shap` | Mean absolute SHAP value across samples |
| `rank` | Rank by importance (1 = most important) |

**`shap_summary.png`** — SHAP beeswarm plot for the top N features (default 20, controlled by `shap_top_n` in the config). Each dot is one sample; colour encodes feature value; x-axis shows the SHAP value (impact on model output).

**`feature_importance_with_clusters.tsv`** — top-N features enriched with correlation-cluster metadata. The schema depends on `--shap-cluster-handling`:

*`representative` mode:*

| Column | Description |
|--------|-------------|
| `feature` | Kept (representative) feature name |
| `mean_abs_shap` | Mean absolute SHAP value |
| `rank` | Importance rank |
| `cluster_members` | Semicolon-separated list of dropped correlated features |
| `cluster_size` | Number of dropped cluster members |

*`expand` mode (default):*

| Column | Description |
|--------|-------------|
| `feature` | Feature name (representative or dropped cluster member) |
| `shap_value` | SHAP value (dropped members inherit the representative's value) |
| `rank` | Rank after expansion |
| `in_cluster` | Whether this feature belongs to a correlation cluster |
| `cluster_representative` | Name of the representative feature for this cluster |
| `was_dropped` | `True` for features removed during correlation filtering |
| `original_rank` | Rank before cluster expansion (`null` for dropped members) |

**`important_features.tsv`** — same schema as `feature_importance_with_clusters.tsv` in `expand` mode. Written only when `shap_cluster_handling = expand` and `export_all_important_features: true` (both are defaults). Use this file as the primary list of biologically relevant features, as it includes all correlated variants grouped under each representative.

#### Correlation clusters

**`correlation_clusters.tsv`** — tab-separated file with one cluster per line. The first field is the representative (kept) feature; subsequent fields are the dropped correlated features.

```
representative_feature<TAB>dropped_member_1<TAB>dropped_member_2<TAB>...
```

#### Model and metadata

**`model/`** — serialised model directory, loadable by `bac-nortia predict --model-path`.

**`training_metadata.json`** — records the settings used during training so that the prediction pipeline can reproduce the same preprocessing:

```json
{
  "model_type": "xgboost",
  "task_type": "binary",
  "feature_names": ["gene_A", "gene_B", "..."],
  "min_af": 0.01,
  "max_af": 0.99,
  "correlation_threshold": 0.95,
  "decision_threshold": 0.1758,
  "threshold_strategy": "val_mcc"
}
```

**`pipeline.log`** — full timestamped log of the run.

## Splitting

Two independent controls shape the train/validation/test split:

- **`--clusters PATH`** — *grouping* by lineage/ST. Samples sharing a cluster stay
  inside one split, so a model cannot be scored on the lineage it memorised.
  Opt-in by supplying the file.
- **`--stratify-split`** — *class balance*, positive against negative. Keeps the
  phenotype ratio even across the splits. **On by default**, and useful with or
  without `--clusters`.

They combine freely:

| | `--stratify-split` (default) | `--no-stratify-split` |
|---|---|---|
| **with `--clusters`** | grouped *and* balanced (`StratifiedGroupKFold`) | grouped only (`GroupShuffleSplit`) |
| **no `--clusters`** | balanced only (stratified `train_test_split`) | neither |

Stratification applies to binary targets only; continuous targets ignore the flag.

On a heavily imbalanced target the two interact: when the positives sit in very
few lineages, grouping alone can hand the test split zero positives, which makes
MCC undefined and reports 0 for a model that ranks perfectly. Stratifying on top
of the grouping avoids that wherever the clusters allow it. Where they do not —
a target with two or three positives in total — bac-nortia falls back to an
unstratified grouped split and says so in `pipeline.log`.

## Feature Correlation Mechanism

Features with a Pearson correlation above `--correlation-threshold` (default 0.95) are grouped into clusters. One representative per cluster is kept; the rest are dropped. SHAP analysis can either report only the representative (`--shap-cluster-handling representative`) or propagate its importance score to all cluster members (`--shap-cluster-handling expand`, the default).

## Testing

**Core tests** (no model download; ~103 tests, 7 skipped when TabPFN is absent):
```bash
uv pip install -e ".[dev]"
uv run pytest tests/ -v
```

**Full tests including TabPFN** (requires HuggingFace auth; downloads ~400 MB on first run):
```bash
uv pip install -e ".[dev,tabpfn]"
hf auth login   # one-time setup — or export HF_TOKEN=...
uv run pytest tests/ -v
```

The TabPFN tests are automatically skipped when `tabpfn` is not installed and enabled when it is, with no test-code changes required.

**TabICL tests** (no token; downloads ~220 MB of checkpoints on first run):
```bash
uv pip install -e ".[dev,tabicl]"
uv run pytest tests/ -v
bash tests/integration_test.sh
```
They are skipped when `tabicl` is not installed. The CI core job installs `[tabicl]`, so they run on every push and pull request; the checkpoints are cached between runs.

The CI `test-tabpfn` job is skipped by default. To trigger it, include `[test-tabpfn]` in the commit message or use the **Run workflow** button on GitHub Actions. The repository must have an `HF_TOKEN` secret set (a HuggingFace read token whose owner has accepted the terms at huggingface.co/Prior-Labs/tabpfn_2_5).

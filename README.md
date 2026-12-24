# bac-nortia

[![Anaconda-Server Badge](https://anaconda.org/bioconda/bac-nortia/badges/version.svg)](https://anaconda.org/bioconda/bac-nortia)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25505174.svg)](https://doi.org/10.5281/zenodo.25505174)

Predict bacterial phenotypes (binary or continuous) from genetic variants with machine learning.

## Installation

### From PyPI

```bash
pip install bac-nortia
```

or:

```
uv pip install bac-nortia
```

Or from a local checkout:

```bash
uv venv && source .venv/bin/activate
uv pip install .
```

All supported models (`catboost`, `xgboost`, `lightgbm`, `tabnet`, `tabpfn`, `tabicl`) are installed by default.

### From Bioconda

```bash
conda install -c conda-forge -c bioconda bac-nortia
```

**Note on TabNet (`--model tabnet`) with Bioconda:** `pytorch-tabnet` is omitted from the Bioconda recipe ([bioconda/bioconda-recipes#73801](https://github.com/bioconda/bioconda-recipes/pull/73801)) because `conda-forge::pytorch-tabnet` has stale upper bounds (`pytorch <2.0`, `numpy <2.0`). Since all of `pytorch-tabnet`'s runtime dependencies (`numpy`, `torch`, `scipy`, `scikit-learn`, `tqdm`) are already present in the Conda environment, users who want `--model tabnet` can finish installing with:

```bash
pip install --no-deps "pytorch-tabnet>=4.1,<4.2"
```

## Quick start

```bash
bac-nortia train \
  --phenotype data.tsv \
  --variant rtab:gene_presence_absence.Rtab \
  --output-dir results

bac-nortia predict \
  --model-path results/model \
  --variant rtab:new_samples.Rtab \
  --output predictions.tsv
```

Example input files are in `tests/data/`.

## Models

| Model | Notes |
|-------|-------|
| `catboost` | **Default.** Good out-of-the-box performance |
| `xgboost` | Fast and robust |
| `lightgbm` | Fast gradient boosting |
| `tabnet` | Deep learning model. Slow on large data; not yet tested at scale |
| `tabpfn` | Pretrained transformer (TabPFN v3.5), binary and continuous targets. Slow on large data; not yet tested at scale. See [Using TabPFN and TabICL](#using-tabpfn-and-tabicl) |
| `tabicl` | Pretrained in-context transformer (TabICLv2). Uses the GPU when available. SHAP is slow. See [Using TabPFN and TabICL](#using-tabpfn-and-tabicl) |

## Inputs

**Phenotype:** a TSV with sample IDs in the first column. The target is the last column, or the one named with `--phenotype-column`. Sample IDs are read as text, so `000123` stays `000123`.

**Variants:** given as `--variant TYPE:PATH`, repeatable to combine files.

| Type | Content |
|------|---------|
| `rtab` | Gene presence/absence (0/1). Use `--float-rtab` for float values such as embeddings |
| `panfeed` | PanFeed patterns (same layout as Rtab) |
| `vcf` | Variant calls |
| `burden` | Gene burden from a VCF; needs `--regions` |

Rtab and panfeed files are rejected on load if they have duplicate or empty sample names, rows of the wrong length, duplicate feature names, or values other than 0/1 (unless `--float-rtab` is set). A sample listed twice with different values stops the run; with the same values it is kept once, with a warning.

## Models

| Model | Notes |
|-------|-------|
| `catboost` | Gradient boosted trees. **Default** |
| `xgboost` | Gradient boosted trees |
| `lightgbm` | Gradient boosted trees |
| `tabnet` | Attention network. Not yet tested at scale |
| `tabpfn` | Pretrained transformer (TabPFN v3.5, `tabpfn>=9.0.0`). Accept the [licence](https://ux.priorlabs.ai/accept-license?hf_repo_id=tabpfn_3_5) once, then log in on first use, for `train` and `predict` (`TABPFN_TOKEN` on cluster nodes or in CI). Needs a GPU above 5000 training samples |
| `tabicl` | In-context transformer (TabICLv2, `tabicl>=2.2.0`). No login; checkpoints download from HuggingFace on first use (`HF_HOME` for a shared cache) |

TabPFN and TabICL train on the features with the highest mutual information with the phenotype (`selected_features.tsv`): 100 by default for TabPFN, 500 for TabICL.

## How training works

1. Load the phenotype and variant files, and keep the samples present in all of them.
2. Drop variants outside `--min-af` / `--max-af`.
3. Split the samples into train / validation / test (see [Splitting](#splitting)).
4. Correlation filter, fitted on the training samples: features correlated above `--correlation-threshold` form a cluster, and only one representative per cluster is kept.
5. Tune hyperparameters with Optuna on cross-validation folds of the training split (see [Tuning](#tuning)).
6. Fit the best model on the training split. XGBoost, LightGBM and CatBoost stop early on the validation split (`early_stopping_rounds`, default 50).
7. Set the decision threshold for binary targets (see [Decision threshold](#decision-threshold)).
8. Evaluate every split, then compute SHAP importance (unless `--no-shap`).
9. Save the model and `training_metadata.json`.

`predict` uses exactly the training features and does not filter by allele frequency again, so it works on a single sample or on a cohort with different frequencies. A training feature missing from the new data is an error unless `--allow-missing-variants` is given; then it counts as absent (0).

## Options

Settings come from `config/default.yaml`, an optional `--config file.yaml`, and CLI flags, which win over the config file. Some settings exist only in YAML, such as `test_size` (0.2), `val_size` (0.1), `early_stopping_rounds` and `shap_background_samples`.

### `bac-nortia train`

| Flag | Default | Description |
|------|---------|-------------|
| `--phenotype PATH` | required | Phenotype TSV |
| `--variant TYPE:PATH` | required | Variant input (repeatable) |
| `--phenotype-column NAME` | last column | Target column |
| `--regions PATH` | — | Regions TSV, required for `burden` |
| `--float-rtab` | off | Allow float values in an `rtab` file |
| `--clusters PATH` | — | Sample → lineage/ST TSV; keeps each lineage within one split |
| `--stratify-split` / `--no-stratify-split` | on | Keep the class ratio equal across splits (binary only) |
| `--min-af` / `--max-af` | `0.01` / `0.99` | Allele-frequency filter |
| `--correlation-threshold` | `0.95` | Pearson correlation above which features are clustered |
| `--model NAME` | `catboost` | `catboost`, `xgboost`, `lightgbm`, `tabnet`, `tabpfn`, `tabicl` |
| `--n-optuna-trials INT` | `50` | Tuning trials |
| `--cv-folds INT` | `5` | Tuning folds |
| `--tuning-metric` | `mcc` | Score of binary tuning trials: `mcc`, `auc` or `f1` |
| `--model-params MODEL:KEY=VALUE` | — | Fix a hyperparameter (`xgboost:max_depth=6`) or set its range (`lightgbm:num_leaves=[15,127]`). Repeatable |
| `--random-seed INT` | none | Seed for splits, tuning and models. Without it, runs differ |
| `--threshold-strategy` | `fixed` | `fixed` or `val_mcc` |
| `--decision-threshold FLOAT` | `0.5` | Cut-off for `fixed`, and the fallback for `val_mcc` |
| `--shap-cluster-handling` | `expand` | `expand`: dropped cluster members inherit their representative's SHAP value. `representative`: kept features only |
| `--shap-importance-threshold FLOAT` | — | Leave out features below this SHAP importance |
| `--shap-nsamples INT` | `auto` | KernelExplainer model calls per row; `auto` = 2 × features + 2048 |
| `--shap-max-samples INT` | `100` | Rows explained by KernelExplainer |
| `--no-shap` | off | Skip SHAP |
| `--panfeed-kmers PATH` / `--panaroo-csv PATH` | — | Readable SHAP labels for `panfeed` inputs |
| `--gff-list PATH` | — | Per-sample GFFs, to name the variant behind each k-mer |
| `--reference-strain NAME [...]` | most common allele | Sample(s) giving the reference allele for variant names |
| `--save-variants` / `--load-variants [DIR]` | off | Save or reuse the filtered matrix, see [Filtered matrix](#filtered-matrix) |
| `--n-jobs INT` | `8` | Parallel jobs, also used to read large Rtab/panfeed files |
| `--use-gpu` / `--no-use-gpu` | on | Use a CUDA GPU, falling back to the CPU. Some models differ between the two, see [CPU vs GPU](#cpu-vs-gpu) |
| `--config PATH` | — | YAML config file |
| `--output-dir PATH` | `results` | Output directory |

### `bac-nortia predict`

| Flag | Description |
|------|-------------|
| `--model-path PATH` | The `model/` folder written by `train` (required) |
| `--variant TYPE:PATH` | Variant input, same types as `train` (required, repeatable) |
| `--output PATH` | Predictions TSV (required) |
| `--regions PATH` | Regions TSV for `burden` |
| `--allow-missing-variants` | Treat missing training features as absent, with a warning |
| `--n-jobs INT` | Reader worker processes (default 8) |

`predict` logs to the console and to `predict.log`, next to the `--output` file.

## Tuning

Hyperparameters are tuned with Optuna. Each model has a default search range for every hyperparameter, and `--model-params` can fix a value or set another range. Optuna's TPE sampler picks the values for each trial from the scores of earlier trials, over 50 trials by default (`--n-optuna-trials`).

Each trial is scored by cross-validation on the training split, 5 folds by default (`--cv-folds`), following the same grouping and stratification as the main split. Binary trials are scored by MCC (`--tuning-metric` also takes `auc` or `f1`), regression trials by mean squared error. The final model is trained on the whole training split with the best trial's hyperparameters.

## Splitting

Two independent options shape the train / validation / test split:

- `--clusters` groups samples by lineage or ST, so a lineage never spans two splits and the model is not scored on lineages it has seen. Samples missing from the file each become their own group; samples whose cluster is `-` always go to training. Each grouped holdout must hold between half and double the requested size (`test_size` 0.2 of 100 samples: 10–40) and, for binary targets, both classes on each side. If the lineages cannot give that, the whole split is random instead, with a warning giving the reason.
- `--stratify-split` (on by default, binary targets only) keeps the positive/negative ratio equal across the splits.

The tuning folds follow the main split, falling back step by step when a scheme is impossible: grouped and balanced, grouped, balanced, random. `pipeline.log` says which applied (`Lineages kept apart: ...`). This matters for rare phenotypes: if the positives sit in a few lineages, a grouped split alone can leave the test set without positives.

Setting `val_size: 0` in the YAML puts every non-test sample into training and switches off everything that needs a validation set: early stopping, `val_mcc` threshold tuning, and the `val` outputs. `test_size: 0` is allowed too, and with both at 0 SHAP falls back to the training set, which is how to train on all samples.

## Decision threshold

For binary targets the model outputs a probability, and the decision threshold turns it into 0/1. `fixed` (default) uses `--decision-threshold` (0.5). `val_mcc` picks the cut-off that maximises MCC on the validation split, which helps with imbalanced phenotypes where a well-ranked model can still put every positive below 0.5; it falls back to the fixed value when there is no validation split, when the split holds a single class, or when the model gives no probabilities. The threshold used is saved in `metrics.tsv` and `training_metadata.json`, and `predict` applies it again.

## CPU vs GPU

With the same `--random-seed`, each model repeats its results on the same device. Between GPU and CPU:

| Model | GPU vs CPU |
|---|---|
| LightGBM | Identical: double-precision histograms on the GPU (`gpu_use_dp`, on by default) |
| TabPFN | Probabilities within ~1e-6: full precision on the GPU (`inference_precision`, float32 by default) |
| TabICL | Probabilities within ~1e-5: no mixed precision on the GPU (`use_amp`, off by default) |
| **XGBoost** | **Different.** The GPU uses its own histogram algorithm and random numbers |
| **CatBoost** | **Different.** The GPU is a separate implementation with other defaults |
| **TabNet** | **Different.** Small rounding differences grow during training |

When results must match across machines, train XGBoost, CatBoost and TabNet with `--no-use-gpu`. For GPU speed at lower precision, turn the defaults off with `--model-params lightgbm:gpu_use_dp=False`, `tabpfn:inference_precision=auto` or `tabicl:use_amp=True`. `training_metadata.json` records the device the model ran on.

## Outputs

| File | Content |
|------|---------|
| `predictions_{train,val,test}.tsv` | `sample`, `y_true`, `y_pred`, and `y_proba` (binary only) |
| `metrics.tsv` | Long format: `split`, `metric`, `value`, plus the model and decision threshold |
| `confusion_matrix_{split}.png` | Binary only, one per non-empty split |
| `best_params.tsv` | The hyperparameters used, including fixed ones |
| `important_features.tsv` | **The main list of relevant features**, with their correlated variants |
| `shap_importance.tsv`, `shap_summary.png` | SHAP per feature, and the beeswarm plot of the top 20 |
| `shap_importance_aggregated.tsv`, `shap_summary_aggregated.png` | SHAP summed per variant, else per gene. Written instead of the plain plot when labels are on |
| `feature_importance_with_clusters.tsv` | Top features with their correlation clusters |
| `correlation_clusters.tsv` | One cluster per line: the representative, then the dropped members |
| `selected_features.tsv` | TabPFN/TabICL only: the features kept by mutual information |
| `model.*` | The trained model, for `predict --model-path` |
| `training_metadata.json` | Features, filter settings, threshold, tuning metric, seed, device and version, used by `predict` |
| `pipeline.log` | Full log of the run, starting with the version and command line |

SHAP is computed on the test set, or on the validation set if `test_size` is 0, or on the training set if both are 0. XGBoost, LightGBM and CatBoost use `TreeExplainer`. TabNet, TabPFN and TabICL use `KernelExplainer`, whose run time is the product of `shap_max_samples` rows (100), `shap_background_samples` training rows (20) and `shap_nsamples` model calls: with 500 features the defaults run about 6 million model rows. `--shap-nsamples 200 --shap-max-samples 50` cuts that 20–30×, at the cost of noisier values for weak features.

### Readable SHAP labels

SHAP tables and plots show `<gene> <variant>` instead of raw ids; anything unresolved keeps its id.

VCF inputs need nothing extra: gene and change come from snpEff `ANN`, e.g. `gyrA S83L`. For panfeed inputs, `--panfeed-kmers kmers_to_hashes.tsv` and `--panaroo-csv gene_presence_absence.csv`, always together, give gene-level labels (`ppa presence`, `ppa k-mer`), and `--gff-list gffs.txt` adds variant level, e.g. `gyrA T83I`, `nfxB Q12*`, `mexR L45fs`. The GFF list holds one path per line, the uncompressed GFFs given to panaroo, with `##FASTA`; the file name without extension is the sample name. `--reference-strain NAME` names variants against one sample instead of the most common allele, e.g. `PAO1` or `H37Rv`; it must be in the panaroo table and the GFF list, but need not be phenotyped.

Each hash is traced through its k-mers to a panaroo cluster, then to a gene-level or variant-level label, on the top 100 features. The thresholds that decide which label it gets (`label_max_genes`, `label_phi_gene`, `label_min_support`, `label_sample_cap`, `label_top_n`) are YAML settings. Every detail of the traceback is a column of `shap_importance.tsv`. If few features can be labelled, a warning gives the reasons, and more warnings cover training sample names missing from the panaroo CSV, a missing `--reference-strain`, and a VCF without `ANN`.

Unitigs (e.g. from unitig-caller) cannot be labelled directly. To label them, give them as a `panfeed` input (`--variant panfeed:unitigs.Rtab`, same layout as Rtab) with a panfeed-style `--panfeed-kmers` file you make yourself: one tab-separated line per unitig and panaroo cluster it falls in, with `cluster`, `sequence` and the unitig id used in the Rtab.

### Filtered matrix

`--save-variants` writes the filtered matrix, the correlation clusters and the settings they came from to the output dir. `--load-variants [DIR]` reads them back and skips filtering:

```bash
bac-nortia train ... --random-seed 1 --save-variants --output-dir run1
bac-nortia train ... --random-seed 1 --load-variants run1 --model lightgbm --output-dir run2
```

## Using TabPFN and TabICL

### 1. First-time setup and model weights

- **TabPFN** (v3.5, `tabpfn>=9.0.0`): uses the v3.5 weights (`TabPFNClassifier` for binary, `TabPFNRegressor` for continuous targets), downloaded on first use. Accept the [Prior Labs v3.5 licence](https://ux.priorlabs.ai/accept-license?hf_repo_id=tabpfn_3_5) once with your Prior Labs account. TabPFN prompts you to log in on first use and stores the token in `~/.cache/tabpfn/auth_token`; on non-interactive cluster nodes or in CI, set `TABPFN_TOKEN` instead. The weights (~900 MB) are cached in `~/.cache/tabpfn` (override with `TABPFN_MODEL_CACHE_DIR`). Because a saved model (`model.tabpfn_fit`) holds only the fitted state and not the network weights, `bac-nortia predict` also loads the weights from that cache (or downloads them using the same login).
- **TabICL** (`tabicl>=2.2.0`): downloads one ~110 MB checkpoint per task type (~220 MB total) from HuggingFace (`jingang/TabICL`) on first use. No login or token is required. Checkpoints are cached in `~/.cache/huggingface/hub`; set `HF_HOME` to use a shared cache directory (for example on cluster nodes without internet access).

### 2. Hardware and sample size limits

- **TabPFN** has a 5,000-sample limit on the CPU. Above 5,000 training samples it requires a CUDA GPU (`--use-gpu`); if `--no-use-gpu` is given or no usable GPU is found, the run stops with an error before variant filtering.
- **TabICL** holds the training context in memory, so memory usage scales with `samples × features`. It runs on CPU or GPU, and is much faster with a CUDA GPU.

### 3. Feature selection and hyperparameter tuning

Both models handle a bounded number of features and keep only the features with the highest mutual information (MI) with the phenotype, computed on the training split after correlation filtering (so every selected feature is a correlation-cluster representative). Variant files (`rtab`, `panfeed`, `vcf`, `burden`) are scored as discrete features and `--float-rtab` inputs as continuous. The selected features and their MI scores are written to `selected_features.tsv`.

- **Feature count (`max_features`):**
  - TabPFN defaults to `tabpfn_max_features: 100` (Optuna tunes `max_features` between 50 and 200).
  - TabICL defaults to `tabicl_max_features: 500` (Optuna tunes `max_features` between 50 and 500).
- **Ensemble size:** Both models also tune the ensemble size (`N_ensemble_configurations` for TabPFN, `n_estimators` for TabICL) across `4`, `8`, `16` or `32`. Run time and SHAP time grow with the ensemble size and feature count; fixing a smaller value or narrowing the range with `--model-params` is faster:

```bash
bac-nortia train --phenotype data.tsv --variant rtab:genes.Rtab --model tabpfn \
  --model-params tabpfn:max_features=100 --model-params tabpfn:N_ensemble_configurations=8 --output-dir out

bac-nortia train --phenotype data.tsv --variant rtab:genes.Rtab --model tabicl \
  --model-params "tabicl:max_features=[100,500]" --model-params tabicl:n_estimators=8 --output-dir out
```

## Testing

```bash
uv pip install -e ".[dev]"
uv run pytest tests/
bash tests/integration_test.sh        # end-to-end CLI runs
```

TabPFN tests are skipped when no Prior Labs token is configured (`TABPFN_TOKEN` or `~/.cache/tabpfn/auth_token`). GPU tests are skipped without CUDA.

In GitHub Actions CI, TabPFN and TabICL tests are skipped so that CI runs do not require accepting a licence or downloading large model weights.

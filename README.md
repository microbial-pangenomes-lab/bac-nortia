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

**Variants:** given as `--variant TYPE:PATH`. Repeat the flag to combine several files.

| Type | Content |
|------|---------|
| `rtab` | Gene presence/absence (0/1). Use `--float-rtab` for float values such as embeddings |
| `panfeed` | PanFeed patterns (same layout as Rtab) |
| `vcf` | Variant calls |
| `burden` | Gene burden from a VCF; needs `--regions` |

Rtab and panfeed files are checked on load. A file is rejected if it has duplicated or empty sample names, rows of the wrong length, duplicated feature names, or values other than 0/1 (unless `--float-rtab` is set).

## How training works

1. Load the phenotype and variant files, and keep the samples present in all of them.
2. Drop variants outside `--min-af` / `--max-af`.
3. Split the samples into train / validation / test (see [Splitting](#splitting)).
4. Correlation filter, fitted on the training samples: features correlated above `--correlation-threshold` form a cluster, and only one representative per cluster is kept (see [Correlation clusters](#correlation-clusters)).
5. Tune hyperparameters with Optuna, using cross-validation on the training split. Each trial is logged. See [Tuning](#tuning).
6. Fit the best model on the training split. XGBoost, LightGBM and CatBoost stop early on the validation split (`early_stopping_rounds`, default 50, also used inside the tuning folds).
7. Set the decision threshold for binary targets (see [Decision threshold](#decision-threshold)).
8. Evaluate every split, then compute SHAP importance (unless `--no-shap`).
9. Save the model and `training_metadata.json`.

`predict` uses exactly the training features. It does not filter by allele frequency again, so it works on a single sample or on a cohort with different frequencies. A training feature missing from the new data is an error unless `--allow-missing-variants` is given; then it counts as absent (0).

## Options

Settings come from `config/default.yaml`, an optional `--config file.yaml`, and CLI flags. CLI flags win over the config file. Some settings exist only in YAML, such as `test_size` (0.2), `val_size` (0.1), `early_stopping_rounds` and `shap_background_samples`.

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
| `--n-optuna-trials INT` | `50` | Tuning trials (at least 1) |
| `--cv-folds INT` | `5` | Tuning folds (at least 2) |
| `--tuning-metric` | `mcc` | Score of binary tuning trials: `mcc`, `auc` (from probabilities) or `f1`, see [Tuning](#tuning) |
| `--model-params MODEL:KEY=VALUE` | — | Fix a hyperparameter (`xgboost:max_depth=6`) or set its tuning range (`lightgbm:num_leaves=[15,127]`). Repeatable |
| `--random-seed INT` | none | Seed for splits, tuning and models. Without it, runs differ |
| `--threshold-strategy` | `fixed` | `fixed` or `val_mcc`, see [Decision threshold](#decision-threshold) |
| `--decision-threshold FLOAT` | `0.5` | Cut-off for `fixed`, and the fallback for `val_mcc` |
| `--shap-cluster-handling` | `expand` | `expand`: dropped cluster members inherit their representative's SHAP value. `representative`: report kept features only |
| `--shap-importance-threshold FLOAT` | — | Leave out features below this SHAP importance |
| `--shap-nsamples INT` | `auto` | KernelExplainer (TabNet, TabPFN, TabICL) model calls per explained row; `auto` = 2 × features + 2048 |
| `--shap-max-samples INT` | `100` | Rows explained by KernelExplainer |
| `--no-shap` | off | Skip SHAP |
| `--panfeed-kmers PATH` / `--panaroo-csv PATH` | — | Readable SHAP labels for `panfeed` inputs, see [SHAP labels](#readable-shap-labels) |
| `--gff-list PATH` | — | Per-sample GFFs, to name the variant behind each k-mer |
| `--reference-strain NAME [...]` | most common allele | Sample(s) giving the reference allele for variant names |
| `--save-variants` | off | Save the filtered matrix and correlation clusters, see [Filtered matrix](#filtered-matrix---save-variants---load-variants) |
| `--load-variants [DIR]` | off | Load the matrix saved by `--save-variants` from DIR (default: `--output-dir`) and skip filtering |
| `--n-jobs INT` | `8` | Parallel jobs, also used to read large Rtab/panfeed files |
| `--use-gpu` / `--no-use-gpu` | on | Use a CUDA GPU for correlation filtering, TabNet, XGBoost, LightGBM, CatBoost, TabPFN and TabICL. Falls back to the CPU when there is no GPU; correlation filtering also falls back when the GPU runs out of memory. Some models give different results on GPU and CPU, see [CPU vs GPU](#cpu-vs-gpu) |
| `--config PATH` | — | YAML config file |
| `--output-dir PATH` | `results` | Output directory |

### `bac-nortia predict`

| Flag | Description |
|------|-------------|
| `--model-path PATH` | The `model/` folder written by `train` (required) |
| `--variant TYPE:PATH` | Variant input, same types as `train` (required, repeatable) |
| `--output PATH` | Predictions TSV (required) |
| `--regions PATH` | Regions TSV for `burden` |
| `--allow-missing-variants` | Treat training features missing from the input as absent, with a warning, instead of failing |
| `--n-jobs INT` | Reader worker processes (default 8) |

`predict` logs to the console and to `predict.log`, next to the `--output` file.

## Tuning

Hyperparameters are tuned with Optuna. Each model has a default search range for every hyperparameter, and `--model-params` can fix a value or set another range. Optuna's TPE sampler picks the values for each trial and uses the scores of earlier trials to decide where to look next. The default is 50 trials (`--n-optuna-trials`).

Each trial is scored by cross-validation on the training split, 5 folds by default (`--cv-folds`). With `--clusters`, a lineage stays inside one fold, and binary folds keep the class ratio unless `--no-stratify-split` is given. Binary trials are scored by MCC (`--tuning-metric` also takes `auc` or `f1`), regression trials by mean squared error. The final model is trained on the whole training split with the hyperparameters of the best trial.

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

## Splitting

Two independent options shape the train / validation / test split:

- **`--clusters`** groups samples by lineage or ST. A lineage never spans two splits, so the model is not scored on lineages it has seen. Samples missing from the clusters file each become their own group, with a warning. Samples whose cluster is `-` always go to training. Each grouped holdout must hold between half and double the asked size (`test_size` 0.2 of 100 samples: 10–40) and, for binary targets, have both classes on each side. If the lineages cannot give that (too few lineages, one lineage too large, too few samples outside `-`, or every sample in `-`), the whole split is random, as without `--clusters`, with a warning giving the reason. To train on all samples instead, set `test_size` and `val_size` to 0.
- **`--stratify-split`** (on by default, binary targets only) keeps the positive/negative ratio equal across the splits.

| | stratified (default) | `--no-stratify-split` |
|---|---|---|
| **with `--clusters`** | grouped and balanced | grouped only |
| **without** | balanced only | random |

The train / validation / test split comes first. The tuning folds use lineages only if that split did; otherwise they are random too. If a fold scheme is impossible (for example fewer lineages than folds, or a fold with only one class), the tuning folds fall back step by step: grouped and balanced, then grouped, then balanced, then random; the train / validation / test split is kept. After tuning, `pipeline.log` gives one line: `Lineages kept apart: train/val/test split and tuning CV`, `... split only`, or `... none`. This matters for rare phenotypes: if the positives sit in a few lineages, a grouped split alone can leave the test set without positives.

A sample listed twice in the phenotype or clusters file with the same values is kept once, with a warning; listed twice with different values, it stops the run. Repeated sample names in an Rtab or VCF header also stop the run.

### No validation split (`val_size: 0`)

Setting `val_size: 0` in the YAML puts every non-test sample into training. Everything that needs a validation set is then switched off automatically:

- **No early stopping.** XGBoost, LightGBM and CatBoost train the full number of trees found by tuning; TabNet runs all `max_epochs`. Early stopping inside the tuning folds still works.
- **No threshold tuning.** `val_mcc` falls back to the fixed `--decision-threshold` (default 0.5) with a warning. `training_metadata.json` records `"threshold_strategy": "fixed"`.
- **No validation results.** There is no `predictions_val.tsv`, no `confusion_matrix_val.png`, and no `val` rows in `metrics.tsv`.

`test_size: 0` is allowed too. If both are 0, SHAP is computed on the training set. Both sizes must be at least 0, and together less than 1.

## Decision threshold

For binary targets the model outputs a probability, and the decision threshold turns it into 0/1:

- **`fixed`** (default) uses `--decision-threshold` (0.5).
- **`val_mcc`** picks the cut-off that maximises MCC on the validation split. This helps with imbalanced phenotypes, where a well-ranked model can still put every positive below 0.5. It falls back to the fixed value when there is no validation split, the split holds a single class, or the model gives no probabilities.

The threshold used is saved in `metrics.tsv` and `training_metadata.json`, and `predict` applies it again.

## Outputs

| File | Content |
|------|---------|
| `predictions_{train,val,test}.tsv` | `sample`, `y_true`, `y_pred`, and `y_proba` (binary only). Not written for an empty split |
| `confusion_matrix_{split}.png` | Binary only, one per non-empty split |
| `metrics.tsv` | Long format: `split`, `metric`, `value`. Binary: accuracy, balanced_accuracy, f1, precision, recall, mcc, auc_roc, plus a `model` / `decision_threshold` row. Continuous: r2, rmse, mae, pearson_r, pearson_p |
| `best_params.tsv` | The hyperparameters used, including fixed ones |
| `shap_importance.tsv` | One row per feature: `feature`, `mean_abs_shap`, `rank`; with labels also `label`, `group` and the traceback details, see [SHAP labels](#readable-shap-labels) |
| `shap_summary.png` | Beeswarm plot of the top `shap_top_n` features (default 20); written only without labels, otherwise replaced by `shap_summary_aggregated.png` |
| `shap_summary_aggregated.png`, `shap_importance_aggregated.tsv` | SHAP summed per variant, else per gene; one row per group. See [SHAP labels](#readable-shap-labels) |
| `feature_importance_with_clusters.tsv` | Top features with their correlation clusters (columns below) |
| `important_features.tsv` | Same as above, written in `expand` mode when `export_all_important_features` is true (both defaults). **The main list of relevant features**, including correlated variants |
| `selected_features.tsv` | TabPFN/TabICL only: `rank`, `feature`, `mutual_information` (nats), `n_cluster_members`, `cluster_members` |
| `correlation_clusters.tsv` | One cluster per line: the representative, then the dropped members, tab-separated |
| `model.*` | The trained model, for `predict --model-path`: `model.pkl`, or `model.cbm` / `model.zip` with `model.metadata.json` (CatBoost / TabNet). TabPFN adds `model.tabpfn_fit`, without the network weights |
| `training_metadata.json` | Model and task type, feature names, filter settings, decision threshold, tuning metric, seed, device and bac-nortia version, used by `predict` |
| `pipeline.log` | Full log of the run, starting with the version and command line |

`feature_importance_with_clusters.tsv` columns:
- `representative` mode: `feature`, `mean_abs_shap`, `rank`, `cluster_members` (`;`-separated), `cluster_size`.
- `expand` mode: `feature`, `shap_value` (inherited from the representative for dropped members), `rank`, `in_cluster`, `cluster_representative`, `was_dropped`, `original_rank`.

**SHAP details.** SHAP is computed on the test set, or on the validation set if `test_size` is 0, or on the training set if both are 0. XGBoost, LightGBM and CatBoost use `TreeExplainer`. TabNet, TabPFN and TabICL use `KernelExplainer`, on the features the model was fitted on. KernelExplainer explains `shap_max_samples` randomly chosen rows (default 100; seeded by `random_seed`) against `shap_background_samples` training rows (default 20), with `shap_nsamples` model calls per row (`auto` = 2 × features + 2048). Its run time grows with the product of these, so it is the slow step on wide inputs: with 500 features the defaults run about 6 million model rows. `--shap-nsamples 200 --shap-max-samples 50` cuts this 20–30×, at the cost of noisier values for weak features; the top features usually stay the same.

### Readable SHAP labels

SHAP tables and plots show `<gene> <variant>` instead of raw ids; anything unresolved keeps its id.

**Inputs**
- **VCF:** nothing extra. Gene and change come from snpEff `ANN`, e.g. `gyrA S83L`.
- **panfeed** (these flags need a `panfeed` input):
  - `--panfeed-kmers kmers_to_hashes.tsv` + `--panaroo-csv gene_presence_absence.csv`, always together: gene level, `ppa presence` / `ppa k-mer`.
  - `--gff-list gffs.txt`: variant level, e.g. `gyrA T83I`, `nfxB Q12*`, `mexR L45fs`, `nalC c.-15G>A`.
  - `--reference-strain NAME` (optional): name variants against this sample instead of the most common allele, e.g. `PAO1` (*P. aeruginosa*), `MG1655` (*E. coli* K-12), `NCTC8325` (*S. aureus*), `H37Rv` (*M. tuberculosis*). It must be in the panaroo table and the GFF list, not necessarily phenotyped.

The GFF list holds one path per line: the uncompressed GFFs given to panaroo, with `##FASTA`. The file name without extension is the sample name:

```bash
ls /data/annotation/*.gff > gffs.txt   # /data/annotation/PAO1.gff -> sample PAO1
```

**Tracing a panfeed hash**
1. **Cluster:** its k-mers give the panaroo cluster. A hash in more than `label_max_genes` (5) clusters keeps its id.
2. **Presence:** if phi with the gene pattern is ≥ `label_phi_gene` (0.9), the label is `<gene> presence`.
3. **Variant:** up to `label_sample_cap` (150) carriers with the k-mer and 150 without are aligned to one reference allele. The difference in the k-mer window that best separates them is named.
   - `orientation`: the k-mer spells the variant or the wild type.
   - Support must be ≥ `label_min_support` (0.7). Otherwise alleles are combined (`gyrA T83I/D87G/D87N`), and failing that the label is `<gene> k-mer`.

Gene names come from panaroo's `Non-unique Gene name`, else the cluster id. The full traceback runs on the top `label_top_n` (100) features, on `n_jobs` processes. Dropped cluster members get gene-level labels.

If few features can be labelled, a warning gives the reasons (e.g. `40 hash not in kmers_to_hashes`). Warnings also show when the training sample names are not columns of the panaroo CSV, when a `--reference-strain` is missing from it, and when a VCF has no snpEff `ANN` field.

**Unitigs** (e.g. from unitig-caller) cannot be labelled directly. To label them, give them as a `panfeed` input (`--variant panfeed:unitigs.Rtab`, same layout as Rtab) with a panfeed-style `--panfeed-kmers` file you make yourself. It has one tab-separated line per unitig and panaroo cluster it falls in: `cluster`, `sequence`, `unitig id` (the id used in the Rtab). The unitig is then traced like a panfeed k-mer.

**Outputs**
- `shap_importance.tsv`: one row per feature. Columns: `label`, `group`, `type`, `gene`, `gene_source`, `cluster`, `annotation` (panaroo product), `phi`, `variant`, `consequence`, `variant_detail`, `orientation`, `support`, `freq_plus` / `freq_minus`, `n_plus`, `n_minus`, `window`, `reference`, `note`.
- `shap_summary_aggregated.png`: SHAP summed per sample (SHAP is additive) per variant (`gyrA T83I (n=4)`), else per gene (`gyrA k-mers (n=3)`, or `ttgR k-mer` for a single feature). `(n=K)` is shown only when K > 1. Dots are coloured by the top member, flipped for wild-type k-mers so that red means the variant is present.
- `shap_importance_aggregated.tsv`: one row per group. Columns: `rank`, `group`, `annotation`, `n_features`, `mean_abs_shap_summed`, `colour_feature`, `colour_flipped`, `features`. It links to `shap_importance.tsv` through `group`.

### Correlation clusters

Features whose Pearson correlation is above `--correlation-threshold` are grouped. Features are processed in file order, and a feature is dropped if it correlates with one already kept. So every cluster has one kept representative, and the result can change slightly if the rows are reordered. SHAP reports the representative only (`representative`), or gives each dropped member the representative's value (`expand`).

### Filtered matrix (`--save-variants`, `--load-variants`)

`--save-variants` writes `filtered_matrix.tsv.gz` (samples × kept features after filtering), `correlation_clusters.tsv` and `filtered_matrix.settings.json` (what the matrix was made from) to the output dir.

`--load-variants [DIR]` loads them from DIR (default: `--output-dir`) and skips filtering. The run stops with an error if a file is missing, or if anything that affects the matrix changed:
- the input files (path, size, modification time);
- the phenotype column;
- `min_af`, `max_af`, `--float-rtab`, `correlation_threshold`.

If the training samples differ (another `random_seed`, `test_size`, `val_size`, `--clusters` or `--stratify-split`, or no seed), the matrix is still loaded, with a warning: the filter was then fitted on samples that may now be in validation or test. If an input file has since been deleted, the matrix is still used, with a warning. When DIR is not the output dir, the clusters are copied there (`predict` needs them); with `--save-variants` as well, the matrix is copied too.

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

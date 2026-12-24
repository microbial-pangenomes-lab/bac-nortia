#!/bin/bash

set +e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

TEST_DATA_DIR="tests/data"

TOTAL_TESTS=0
PASSED_TESTS=0
FAILED_TESTS=0

run_test() {
    local test_name="$1"
    local command="$2"
    
    TOTAL_TESTS=$((TOTAL_TESTS + 1))
    echo -e "\n${YELLOW}=== Running test: $test_name ===${NC}"
    echo -e "${YELLOW}Command: $command${NC}"
    
    if uv run python -m bac_nortia ${command}; then
        echo -e "${GREEN}✓ Test passed: $test_name${NC}"
        PASSED_TESTS=$((PASSED_TESTS + 1))
        return 0
    else
        local exit_code=$?
        echo -e "${RED}✗ Test failed: $test_name (exit code: $exit_code)${NC}"
        FAILED_TESTS=$((FAILED_TESTS + 1))
        return 1
    fi
}

test_error_handling() {
    local test_name="$1"
    local command="$2"
    
    TOTAL_TESTS=$((TOTAL_TESTS + 1))
    echo -e "\n${YELLOW}=== Testing error handling: $test_name ===${NC}"
    echo -e "${YELLOW}Command: $command${NC}"
    
    if uv run python -m bac_nortia ${command} 2>/dev/null; then
        echo -e "${RED}✗ Error handling test failed: $test_name (command should have failed but succeeded)${NC}"
        FAILED_TESTS=$((FAILED_TESTS + 1))
        return 1
    else
        echo -e "${GREEN}✓ Error handling test passed: $test_name (command failed as expected)${NC}"
        PASSED_TESTS=$((PASSED_TESTS + 1))
        return 0
    fi
}

check_metadata() {
    local test_name="$1"
    local metadata_file="$2"
    local pattern="$3"

    TOTAL_TESTS=$((TOTAL_TESTS + 1))
    if [ -f "$metadata_file" ] && grep -q "$pattern" "$metadata_file"; then
        echo -e "${GREEN}✓ Metadata check passed: $test_name${NC}"
        PASSED_TESTS=$((PASSED_TESTS + 1))
        return 0
    else
        echo -e "${RED}✗ Metadata check failed: $test_name (expected '$pattern' in $metadata_file)${NC}"
        FAILED_TESTS=$((FAILED_TESTS + 1))
        return 1
    fi
}

check_absent() {
    local test_name="$1"
    local file="$2"
    local pattern="$3"

    TOTAL_TESTS=$((TOTAL_TESTS + 1))
    if [ -f "$file" ] && ! grep -q "$pattern" "$file"; then
        echo -e "${GREEN}✓ Absence check passed: $test_name${NC}"
        PASSED_TESTS=$((PASSED_TESTS + 1))
        return 0
    else
        echo -e "${RED}✗ Absence check failed: $test_name ('$pattern' should not be in $file)${NC}"
        FAILED_TESTS=$((FAILED_TESTS + 1))
        return 1
    fi
}

check_python() {
    local test_name="$1"
    local snippet="$2"

    TOTAL_TESTS=$((TOTAL_TESTS + 1))
    echo -e "\n${YELLOW}=== Checking: $test_name ===${NC}"
    if uv run python -c "$snippet"; then
        echo -e "${GREEN}✓ Check passed: $test_name${NC}"
        PASSED_TESTS=$((PASSED_TESTS + 1))
        return 0
    else
        echo -e "${RED}✗ Check failed: $test_name${NC}"
        FAILED_TESTS=$((FAILED_TESTS + 1))
        return 1
    fi
}

TEMP_DIR=$(mktemp -d)
TRAIN_OUTPUT_DIR="$TEMP_DIR/train_output"
PREDICT_OUTPUT_DIR="$TEMP_DIR/predict_output"
mkdir -p "$TRAIN_OUTPUT_DIR"
mkdir -p "$PREDICT_OUTPUT_DIR"

echo -e "${YELLOW}=== Integration Tests for bac-nortia CLI ===${NC}"
echo -e "Using test data from: $TEST_DATA_DIR"
echo -e "Temporary output directory: $TEMP_DIR"

run_test "Train with rtab data (xgboost)" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_rtab_xgboost \
    --no-shap"

run_test "Train with rtab data (catboost)" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --model catboost \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_rtab_catboost \
    --no-shap"

run_test "Train with rtab data (lightgbm)" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --model lightgbm \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_rtab_lightgbm \
    --no-shap"

run_test "Train with custom preprocessing parameters" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --min-af 0.05 \
    --max-af 0.95 \
    --correlation-threshold 0.9 \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_custom_preprocessing \
    --no-shap"

if [ -f "$TEST_DATA_DIR/hashes_to_patterns.tsv" ]; then
    run_test "Train with multiple variant types (rtab + panfeed)" \
    "train \
        --phenotype $TEST_DATA_DIR/data.tsv \
        --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
        --variant panfeed:$TEST_DATA_DIR/hashes_to_patterns.tsv \
        --phenotype-column phenotype \
        --n-optuna-trials 1 \
        --cv-folds 2 \
        --output-dir $TRAIN_OUTPUT_DIR/train_multiple_variants \
        --no-shap"
fi

if [ -f "$TEST_DATA_DIR/rare.vcf.gz" ] && [ -f "$TEST_DATA_DIR/regions.tsv" ]; then
    run_test "Train with burden data (xgboost)" \
    "train \
        --phenotype $TEST_DATA_DIR/data.tsv \
        --variant burden:$TEST_DATA_DIR/rare.vcf.gz \
        --regions $TEST_DATA_DIR/regions.tsv \
        --phenotype-column phenotype \
        --min-af 0.0 \
        --n-optuna-trials 1 \
        --cv-folds 2 \
        --output-dir $TRAIN_OUTPUT_DIR/train_burden \
        --no-shap"

    if [ -d "$TRAIN_OUTPUT_DIR/train_burden" ]; then
        run_test "Predict using burden model" \
        "predict \
            --model-path $TRAIN_OUTPUT_DIR/train_burden \
            --variant burden:$TEST_DATA_DIR/rare.vcf.gz \
            --regions $TEST_DATA_DIR/regions.tsv \
            --output $PREDICT_OUTPUT_DIR/predictions_burden.tsv"
    fi
fi

if [ -d "$TRAIN_OUTPUT_DIR/train_rtab_xgboost" ]; then
    run_test "Predict using trained model" \
    "predict \
        --model-path $TRAIN_OUTPUT_DIR/train_rtab_xgboost \
        --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
        --output $PREDICT_OUTPUT_DIR/predictions.tsv"
fi

if [ -d "$TRAIN_OUTPUT_DIR/train_rtab_xgboost" ]; then
    run_test "Predict with allow-missing-variants" \
    "predict \
        --model-path $TRAIN_OUTPUT_DIR/train_rtab_xgboost \
        --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
        --output $PREDICT_OUTPUT_DIR/predictions_missing_allowed.tsv \
        --allow-missing-variants"
fi

test_error_handling "Missing phenotype file" \
"train \
    --phenotype /nonexistent/phenotypes.tsv \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_error_missing_phenotype \
    --no-shap"

test_error_handling "Missing variant file" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:/nonexistent/variants.Rtab \
    --phenotype-column phenotype \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_error_missing_variant \
    --no-shap"

test_error_handling "Invalid variant type" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant invalid_type:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_error_invalid_type \
    --no-shap"

test_error_handling "Missing required phenotype argument" \
"train \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_error_missing_required \
    --no-shap"

if [ "${GITHUB_ACTIONS:-}" != "true" ] && uv run python -c "import os, pathlib, tabpfn; assert os.environ.get('TABPFN_TOKEN') or (pathlib.Path.home() / '.cache/tabpfn/auth_token').is_file()" 2>/dev/null; then
    run_test "Train with TabPFN model" \
    "train \
        --phenotype $TEST_DATA_DIR/data.tsv \
        --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
        --phenotype-column phenotype \
        --model tabpfn \
        --n-optuna-trials 1 \
        --cv-folds 2 \
        --output-dir $TRAIN_OUTPUT_DIR/train_rtab_tabpfn \
        --no-shap"

    run_test "Train a continuous target with TabPFN" \
    "train \
        --phenotype $TEST_DATA_DIR/data.tsv \
        --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
        --phenotype-column covariate1 \
        --model tabpfn \
        --random-seed 42 \
        --n-optuna-trials 1 \
        --cv-folds 2 \
        --output-dir $TRAIN_OUTPUT_DIR/train_rtab_tabpfn_continuous \
        --no-shap"

    check_metadata "TabPFN continuous target persisted" \
        "$TRAIN_OUTPUT_DIR/train_rtab_tabpfn_continuous/training_metadata.json" '"task_type": "continuous"'
else
    echo -e "${YELLOW}Skipping TabPFN test (tabpfn not installed, not authenticated, or running in GitHub Actions)${NC}"
fi

if [ "${GITHUB_ACTIONS:-}" != "true" ] && uv run python -c "import tabicl" 2>/dev/null; then
    run_test "Train with TabICL model" \
    "train \
        --phenotype $TEST_DATA_DIR/data.tsv \
        --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
        --phenotype-column phenotype \
        --model tabicl \
        --random-seed 42 \
        --n-optuna-trials 1 \
        --cv-folds 2 \
        --output-dir $TRAIN_OUTPUT_DIR/train_rtab_tabicl \
        --no-shap"

    check_metadata "model_type=tabicl persisted" \
        "$TRAIN_OUTPUT_DIR/train_rtab_tabicl/training_metadata.json" '"model_type": "tabicl"'

    check_python "TabICL runs on the GPU when there is one" \
"import torch
log = open('$TRAIN_OUTPUT_DIR/train_rtab_tabicl/pipeline.log').read()
expected = 'TabICL on cuda' if torch.cuda.is_available() else 'TabICL on cpu'
assert expected in log, expected + ' not in pipeline.log'
print(expected)"

    run_test "Train a continuous target with TabICL" \
    "train \
        --phenotype $TEST_DATA_DIR/data.tsv \
        --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
        --phenotype-column covariate1 \
        --model tabicl \
        --random-seed 42 \
        --n-optuna-trials 1 \
        --cv-folds 2 \
        --output-dir $TRAIN_OUTPUT_DIR/train_rtab_tabicl_continuous \
        --no-shap"

    check_metadata "TabICL continuous target persisted" \
        "$TRAIN_OUTPUT_DIR/train_rtab_tabicl_continuous/training_metadata.json" '"task_type": "continuous"'

    run_test "Train with TabICL on the CPU (--no-use-gpu)" \
    "train \
        --phenotype $TEST_DATA_DIR/data.tsv \
        --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
        --phenotype-column phenotype \
        --model tabicl \
        --no-use-gpu \
        --random-seed 42 \
        --n-optuna-trials 1 \
        --cv-folds 2 \
        --output-dir $TRAIN_OUTPUT_DIR/train_rtab_tabicl_cpu \
        --no-shap"

    check_metadata "--no-use-gpu keeps TabICL on the CPU" \
        "$TRAIN_OUTPUT_DIR/train_rtab_tabicl_cpu/pipeline.log" 'TabICL on cpu'

    run_test "Predict using a TabICL model" \
    "predict \
        --model-path $TRAIN_OUTPUT_DIR/train_rtab_tabicl \
        --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
        --output $PREDICT_OUTPUT_DIR/predictions_tabicl.tsv"

    check_python "a reloaded TabICL model reproduces the training-run probabilities" \
"import pandas as pd
d = '$TRAIN_OUTPUT_DIR/train_rtab_tabicl/predictions_'
train = pd.concat([pd.read_csv(d + s + '.tsv', sep='\t') for s in ('train', 'val', 'test')])
pred = pd.read_csv('$PREDICT_OUTPUT_DIR/predictions_tabicl.tsv', sep='\t')
m = train.merge(pred, on='sample', suffixes=('_train', '_pred'))
assert len(m) == len(train), 'not every training sample was predicted'
diff = (m['y_proba_train'] - m['y_proba_pred']).abs().max()
assert diff < 1e-4, 'reloaded model gives different probabilities'
print('max difference', float(diff), 'over', len(m), 'samples')"

    run_test "Train with TabICL and SHAP on the selected features" \
    "train \
        --phenotype $TEST_DATA_DIR/data.tsv \
        --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
        --phenotype-column phenotype \
        --model tabicl \
        --model-params tabicl:max_features=10 \
        --model-params tabicl:n_estimators=2 \
        --no-use-gpu \
        --random-seed 42 \
        --n-optuna-trials 1 \
        --cv-folds 2 \
        --output-dir $TRAIN_OUTPUT_DIR/train_rtab_tabicl_shap"

    check_python "selected_features.tsv lists the 10 features and SHAP covers exactly them" \
"import pandas as pd
d = '$TRAIN_OUTPUT_DIR/train_rtab_tabicl_shap/'
sel = pd.read_csv(d + 'selected_features.tsv', sep='\t', keep_default_na=False)
shap = pd.read_csv(d + 'shap_importance.tsv', sep='\t')
assert len(sel) == 10, len(sel)
assert set(shap['feature']) == set(sel['feature']), 'SHAP features differ from the selected ones'
print(sel.head(3).to_string(index=False))"

    check_metadata "Rtab input uses discrete mutual information" \
        "$TRAIN_OUTPUT_DIR/train_rtab_tabicl_shap/pipeline.log" 'Mutual information (discrete)'

    run_test "Train with TabICL on --float-rtab embeddings" \
    "train \
        --phenotype $TEST_DATA_DIR/data.tsv \
        --variant rtab:$TEST_DATA_DIR/embeddings.Rtab \
        --phenotype-column phenotype \
        --float-rtab \
        --model tabicl \
        --model-params tabicl:max_features=10 \
        --model-params tabicl:n_estimators=2 \
        --no-use-gpu \
        --random-seed 42 \
        --n-optuna-trials 1 \
        --cv-folds 2 \
        --output-dir $TRAIN_OUTPUT_DIR/train_float_tabicl \
        --no-shap"

    check_metadata "--float-rtab uses continuous mutual information" \
        "$TRAIN_OUTPUT_DIR/train_float_tabicl/pipeline.log" 'Mutual information (continuous)'
else
    echo -e "${YELLOW}Skipping TabICL tests (tabicl not installed or running in GitHub Actions)${NC}"
fi

run_test "Train with TabNet model" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --model tabnet \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_rtab_tabnet \
    --no-shap"

run_test "Train with custom model parameters" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --model xgboost \
    --model-params xgboost:max_depth=3 \
    --model-params xgboost:n_estimators=10 \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_custom_params \
    --no-shap"

run_test "Train with custom resource settings" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --n-jobs 2 \
    --no-use-gpu \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_custom_resources \
    --no-shap"

if [ -f "$TEST_DATA_DIR/clusters.txt" ]; then
    run_test "Train with clusters for grouped splitting" \
    "train \
        --phenotype $TEST_DATA_DIR/data.tsv \
        --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
        --phenotype-column phenotype \
        --clusters $TEST_DATA_DIR/clusters.txt \
        --n-optuna-trials 1 \
        --cv-folds 2 \
        --output-dir $TRAIN_OUTPUT_DIR/train_with_clusters \
        --no-shap"

    # Only stratified runs log "Grouped split class balance".
    run_test "Train grouped but without class stratification" \
    "train \
        --phenotype $TEST_DATA_DIR/data.tsv \
        --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
        --phenotype-column phenotype \
        --clusters $TEST_DATA_DIR/clusters.txt \
        --no-stratify-split \
        --n-optuna-trials 1 \
        --cv-folds 2 \
        --output-dir $TRAIN_OUTPUT_DIR/train_no_stratify_grouped \
        --no-shap"

    check_metadata "stratification on by default with --clusters" \
        "$TRAIN_OUTPUT_DIR/train_with_clusters/pipeline.log" "Grouped split class balance"

    check_absent "--no-stratify-split disables it" \
        "$TRAIN_OUTPUT_DIR/train_no_stratify_grouped/pipeline.log" "Grouped split class balance"
fi

# No clusters file: --stratify-split alone takes the ungrouped path.
run_test "Train without class stratification and without clusters" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --no-stratify-split \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_no_stratify_plain \
    --no-shap"

check_absent "no --clusters means no grouped split" \
    "$TRAIN_OUTPUT_DIR/train_no_stratify_plain/pipeline.log" "Applying Grouped Split"

run_test "Train with save-variants flag and custom output directory" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --save-variants \
    --output-dir $TRAIN_OUTPUT_DIR/train_with_save_variants \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --no-shap"

run_test "Train without random-seed (should work without seed)" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_no_seed \
    --no-shap"

run_test "Train with explicit random-seed" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --random-seed 42 \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_with_seed \
    --no-shap"

# Both runs use --random-seed 42, so they differ only in the cut-off.

run_test "Train with a fixed decision threshold (0.3)" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --threshold-strategy fixed \
    --decision-threshold 0.3 \
    --random-seed 42 \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_threshold_low \
    --no-shap"

run_test "Train with a fixed decision threshold (0.9)" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --threshold-strategy fixed \
    --decision-threshold 0.9 \
    --random-seed 42 \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_threshold_high \
    --no-shap"

run_test "Train a continuous target (threshold does not apply)" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column covariate1 \
    --random-seed 42 \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_threshold_continuous \
    --no-shap"

check_metadata "threshold_strategy=fixed persisted" \
    "$TRAIN_OUTPUT_DIR/train_threshold_low/training_metadata.json" '"threshold_strategy": "fixed"'

check_metadata "decision_threshold=0.3 persisted" \
    "$TRAIN_OUTPUT_DIR/train_threshold_low/training_metadata.json" '"decision_threshold": 0.3'

check_metadata "threshold_strategy defaults to fixed" \
    "$TRAIN_OUTPUT_DIR/train_rtab_xgboost/training_metadata.json" '"threshold_strategy": "fixed"'

check_metadata "metrics.tsv records the threshold used" \
    "$TRAIN_OUTPUT_DIR/train_threshold_low/metrics.tsv" '^model.*decision_threshold'

check_absent "continuous target gets no decision threshold" \
    "$TRAIN_OUTPUT_DIR/train_threshold_continuous/metrics.tsv" 'decision_threshold'

check_python "y_pred honours the stored threshold, not 0.5" \
"import json
import pandas as pd
for name in ['train_threshold_low', 'train_threshold_high']:
    d = '$TRAIN_OUTPUT_DIR/' + name
    t = json.load(open(d + '/training_metadata.json'))['decision_threshold']
    p = pd.read_csv(d + '/predictions_test.tsv', sep='\t')
    expected = (p['y_proba'] >= t).astype(int)
    assert (p['y_pred'].astype(int) == expected).all(), name + ': y_pred ignores the threshold'
    print(name, 'threshold', t, 'positives', int(p['y_pred'].sum()))"

# Compared within each run, not across runs.
check_python "the threshold moves the outcome away from the 0.5 default" \
"import json
import pandas as pd
moved = 0
for name in ['train_threshold_low', 'train_threshold_high']:
    d = '$TRAIN_OUTPUT_DIR/' + name
    t = json.load(open(d + '/training_metadata.json'))['decision_threshold']
    p = pd.read_csv(d + '/predictions_test.tsv', sep='\t')
    stored = (p['y_proba'] >= t).astype(int)
    default = (p['y_proba'] >= 0.5).astype(int)
    if t < 0.5:
        assert stored.sum() >= default.sum(), name + ': lowering the threshold lost positives'
    else:
        assert stored.sum() <= default.sum(), name + ': raising the threshold gained positives'
    moved += int((stored != default).any())
    print(name, 'threshold', t, '->', int(stored.sum()), 'positives vs', int(default.sum()), 'at 0.5')
assert moved, 'neither threshold changed the outcome versus the 0.5 default'"

# Same --random-seed 42 seeds Optuna, so both runs must give identical probabilities.
check_python "the same --random-seed reproduces the same model" \
"import numpy as np
import pandas as pd
low = pd.read_csv('$TRAIN_OUTPUT_DIR/train_threshold_low/predictions_test.tsv', sep='\t')
high = pd.read_csv('$TRAIN_OUTPUT_DIR/train_threshold_high/predictions_test.tsv', sep='\t')
assert np.allclose(low['y_proba'], high['y_proba']), 'same seed gave different probabilities'
a = pd.read_csv('$TRAIN_OUTPUT_DIR/train_threshold_low/best_params.tsv', sep='\t')
b = pd.read_csv('$TRAIN_OUTPUT_DIR/train_threshold_high/best_params.tsv', sep='\t')
assert a.equals(b), 'same seed chose different hyperparameters'
print('reproducible: max proba difference', float(np.max(np.abs(low['y_proba'] - high['y_proba']))))"

run_test "Predict with a model carrying a fixed threshold" \
"predict \
    --model-path $TRAIN_OUTPUT_DIR/train_threshold_low \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --output $PREDICT_OUTPUT_DIR/predictions_threshold.tsv"

check_python "predict reapplies the stored threshold" \
"import json
import pandas as pd
t = json.load(open('$TRAIN_OUTPUT_DIR/train_threshold_low/training_metadata.json'))['decision_threshold']
p = pd.read_csv('$PREDICT_OUTPUT_DIR/predictions_threshold.tsv', sep='\t')
assert (p['y_pred'].astype(int) == (p['y_proba'] >= t).astype(int)).all(), 'predict ignored the threshold'
print('predict used threshold', t)"

test_error_handling "Invalid threshold strategy" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --threshold-strategy nonsense \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_error_threshold_strategy \
    --no-shap"

run_test "Train with float-rtab flag for embeddings" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:$TEST_DATA_DIR/embeddings.Rtab \
    --phenotype-column phenotype \
    --float-rtab \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_with_float_rtab \
    --no-shap"

check_metadata "float_rtab=true persisted for float-rtab model" \
    "$TRAIN_OUTPUT_DIR/train_with_float_rtab/training_metadata.json" '"float_rtab": true'

check_metadata "float_rtab=false persisted for regular model" \
    "$TRAIN_OUTPUT_DIR/train_rtab_xgboost/training_metadata.json" '"float_rtab": false'

test_error_handling "Invalid combination: float-rtab with VCF" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant vcf:$TEST_DATA_DIR/common.vcf.gz \
    --phenotype-column phenotype \
    --float-rtab \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_error_float_rtab_vcf \
    --no-shap"

if [ -f "$TRAIN_OUTPUT_DIR/train_with_save_variants/filtered_matrix.tsv.gz" ]; then
    echo -e "${GREEN}✓ Saved variants matrix found in correct location${NC}"
else
    echo -e "${RED}✗ Saved variants matrix not found in expected location${NC}"
    FAILED_TESTS=$((FAILED_TESTS + 1))
fi

if [ -f "$TRAIN_OUTPUT_DIR/train_with_save_variants/filtered_matrix.tsv.gz" ]; then
    run_test "Train with existing saved variants file (second run)" \
    "train \
        --phenotype $TEST_DATA_DIR/data.tsv \
        --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
        --phenotype-column phenotype \
        --load-variants $TRAIN_OUTPUT_DIR/train_with_save_variants \
        --output-dir $TRAIN_OUTPUT_DIR/train_with_save_variants_second_run \
        --n-optuna-trials 1 \
        --cv-folds 2 \
        --no-shap"
fi

# --use-gpu also moves the model to the GPU, so predictions are not compared.

run_test "Train on panfeed with --use-gpu" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant panfeed:$TEST_DATA_DIR/hashes_to_patterns.tsv \
    --phenotype-column phenotype \
    --use-gpu \
    --save-variants \
    --random-seed 42 \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_gpu_correlation \
    --no-shap"

run_test "Train on panfeed with --no-use-gpu" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant panfeed:$TEST_DATA_DIR/hashes_to_patterns.tsv \
    --phenotype-column phenotype \
    --no-use-gpu \
    --save-variants \
    --random-seed 42 \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_cpu_correlation \
    --no-shap"

check_metadata "--no-use-gpu filters on the CPU" \
    "$TRAIN_OUTPUT_DIR/train_cpu_correlation/pipeline.log" "Correlation filter on CPU"

check_python "--use-gpu filters on the GPU when there is one" \
"import torch
log = open('$TRAIN_OUTPUT_DIR/train_gpu_correlation/pipeline.log').read()
expected = 'Correlation filter on GPU' if torch.cuda.is_available() else 'No CUDA device found'
assert expected in log, expected + ' not in pipeline.log'
print(expected)"

check_python "GPU and CPU correlation filtering keep the same features and clusters" \
"import gzip
a = '$TRAIN_OUTPUT_DIR/train_gpu_correlation'
b = '$TRAIN_OUTPUT_DIR/train_cpu_correlation'
assert open(a + '/correlation_clusters.tsv').read() == open(b + '/correlation_clusters.tsv').read(), 'clusters differ'
assert gzip.open(a + '/filtered_matrix.tsv.gz').read() == gzip.open(b + '/filtered_matrix.tsv.gz').read(), 'filtered matrices differ'
print('identical')"

# Rerun on a copy of the CPU run loads its saved filtered_matrix.tsv.gz instead of filtering
cp -r "$TRAIN_OUTPUT_DIR/train_cpu_correlation" "$TRAIN_OUTPUT_DIR/train_cached_matrix"
run_test "Rerun on panfeed loads the saved filtered matrix (--load-variants)" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant panfeed:$TEST_DATA_DIR/hashes_to_patterns.tsv \
    --phenotype-column phenotype \
    --no-use-gpu \
    --load-variants \
    --random-seed 42 \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_cached_matrix \
    --no-shap"

check_metadata "rerun loaded the saved matrix" \
    "$TRAIN_OUTPUT_DIR/train_cached_matrix/pipeline.log" "Loading saved variants from"

check_python "the cached matrix gives the same model" \
"a = open('$TRAIN_OUTPUT_DIR/train_cached_matrix/predictions_test.tsv').read()
b = open('$TRAIN_OUTPUT_DIR/train_cpu_correlation/predictions_test.tsv').read()
assert a == b, 'predictions differ after reading the cached matrix'
print('identical')"

echo -e "\n${YELLOW}=== Integration Test Summary ===${NC}"
echo -e "Total tests: $TOTAL_TESTS"
echo -e "Passed: ${GREEN}$PASSED_TESTS${NC}"
echo -e "Failed: ${RED}$FAILED_TESTS${NC}"

if [ -d "$TEMP_DIR" ]; then
    echo -e "${YELLOW}Cleaning up temporary directory: $TEMP_DIR${NC}"
    rm -rf "$TEMP_DIR"
fi

if [ $FAILED_TESTS -gt 0 ]; then
    echo -e "${RED}Some tests failed!${NC}"
    exit 1
else
    echo -e "${GREEN}All tests passed!${NC}"
    exit 0
fi

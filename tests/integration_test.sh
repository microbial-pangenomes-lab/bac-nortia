#!/bin/bash

# Integration tests for bac-nortia CLI
# Tests various command combinations to ensure the CLI works correctly for end users

set +e  # Don't exit on first error - we want to test all scenarios

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'  # No Color

# Test data directory
TEST_DATA_DIR="tests/data"

# Counters
TOTAL_TESTS=0
PASSED_TESTS=0
FAILED_TESTS=0

# Function to run a test and report results
run_test() {
    local test_name="$1"
    local command="$2"
    
    TOTAL_TESTS=$((TOTAL_TESTS + 1))
    echo -e "\n${YELLOW}=== Running test: $test_name ===${NC}"
    echo -e "${YELLOW}Command: $command${NC}"
    
    # Run the command with uv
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

# Function to test error handling
test_error_handling() {
    local test_name="$1"
    local command="$2"
    
    TOTAL_TESTS=$((TOTAL_TESTS + 1))
    echo -e "\n${YELLOW}=== Testing error handling: $test_name ===${NC}"
    echo -e "${YELLOW}Command: $command${NC}"
    
    # Run the command with uv and expect it to fail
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

# Create temporary directories for test outputs
TEMP_DIR=$(mktemp -d)
TRAIN_OUTPUT_DIR="$TEMP_DIR/train_output"
PREDICT_OUTPUT_DIR="$TEMP_DIR/predict_output"
mkdir -p "$TRAIN_OUTPUT_DIR"
mkdir -p "$PREDICT_OUTPUT_DIR"

echo -e "${YELLOW}=== Integration Tests for bac-nortia CLI ===${NC}"
echo -e "Using test data from: $TEST_DATA_DIR"
echo -e "Temporary output directory: $TEMP_DIR"

# Test 1: Basic train command with rtab data
run_test "Train with rtab data (xgboost)" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_rtab_xgboost \
    --no-shap"

# Test 2: Train with different model (catboost)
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

# Test 3: Train with different model (lightgbm)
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

# Test 4: Train with preprocessing overrides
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

# Test 5: Train with multiple variant types (if available)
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

# Test 6: Predict using a trained model (if training succeeded)
if [ -d "$TRAIN_OUTPUT_DIR/train_rtab_xgboost" ]; then
    run_test "Predict using trained model" \
    "predict \
        --model-path $TRAIN_OUTPUT_DIR/train_rtab_xgboost \
        --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
        --output $PREDICT_OUTPUT_DIR/predictions.tsv"
fi

# Test 7: Predict with allow-missing-variants flag
if [ -d "$TRAIN_OUTPUT_DIR/train_rtab_xgboost" ]; then
    run_test "Predict with allow-missing-variants" \
    "predict \
        --model-path $TRAIN_OUTPUT_DIR/train_rtab_xgboost \
        --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
        --output $PREDICT_OUTPUT_DIR/predictions_missing_allowed.tsv \
        --allow-missing-variants"
fi

# Test 8: Error handling - missing phenotype file
test_error_handling "Missing phenotype file" \
"train \
    --phenotype /nonexistent/phenotypes.tsv \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_error_missing_phenotype \
    --no-shap"

# Test 9: Error handling - missing variant file
test_error_handling "Missing variant file" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:/nonexistent/variants.Rtab \
    --phenotype-column phenotype \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_error_missing_variant \
    --no-shap"

# Test 10: Error handling - invalid variant type
test_error_handling "Invalid variant type" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant invalid_type:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_error_invalid_type \
    --no-shap"

# Test 11: Error handling - missing required arguments
test_error_handling "Missing required phenotype argument" \
"train \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_error_missing_required \
    --no-shap"

# Test 12: Test TabPFN model (only if tabpfn is installed)
if python -c "import tabpfn" 2>/dev/null; then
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
else
    echo -e "${YELLOW}Skipping TabPFN test (tabpfn not installed)${NC}"
fi

# Test 13: Test TabNet model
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

# Test 14: Test with custom model parameters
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

# Test 15: Test with different resource settings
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

# Test 16: Test clusters functionality for grouped splitting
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
fi

# Test 17: Test save-variants flag with custom output directory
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

# Test 18: Test that random-seed is optional (no seed by default)
run_test "Train without random-seed (should work without seed)" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_no_seed \
    --no-shap"

# Test 19: Test that random-seed can be explicitly set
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

# Test 20: Test emb functionality for embeddings
run_test "Train with emb flag for embeddings" \
"train \
    --phenotype $TEST_DATA_DIR/data.tsv \
    --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
    --phenotype-column phenotype \
    --emb \
    --n-optuna-trials 1 \
    --cv-folds 2 \
    --output-dir $TRAIN_OUTPUT_DIR/train_with_emb \
    --no-shap"

# Verify that the filtered matrix file is created in the correct location
if [ -f "$TRAIN_OUTPUT_DIR/train_with_save_variants/filtered_matrix.tsv.gz" ]; then
    echo -e "${GREEN}✓ Saved variants matrix found in correct location${NC}"
else
    echo -e "${RED}✗ Saved variants matrix not found in expected location${NC}"
    FAILED_TESTS=$((FAILED_TESTS + 1))
fi

# Test 21: Test that saved variants file can be loaded in subsequent run
if [ -f "$TRAIN_OUTPUT_DIR/train_with_save_variants/filtered_matrix.tsv.gz" ]; then
    run_test "Train with existing saved variants file (second run)" \
    "train \
        --phenotype $TEST_DATA_DIR/data.tsv \
        --variant rtab:$TEST_DATA_DIR/gene_presence_absence.Rtab \
        --phenotype-column phenotype \
        --save-variants \
        --output-dir $TRAIN_OUTPUT_DIR/train_with_save_variants_second_run \
        --n-optuna-trials 1 \
        --cv-folds 2 \
        --no-shap"
fi

# Summary
echo -e "\n${YELLOW}=== Integration Test Summary ===${NC}"
echo -e "Total tests: $TOTAL_TESTS"
echo -e "Passed: ${GREEN}$PASSED_TESTS${NC}"
echo -e "Failed: ${RED}$FAILED_TESTS${NC}"

# Cleanup
if [ -d "$TEMP_DIR" ]; then
    echo -e "${YELLOW}Cleaning up temporary directory: $TEMP_DIR${NC}"
    rm -rf "$TEMP_DIR"
fi

# Exit with appropriate code
if [ $FAILED_TESTS -gt 0 ]; then
    echo -e "${RED}Some tests failed!${NC}"
    exit 1
else
    echo -e "${GREEN}All tests passed!${NC}"
    exit 0
fi

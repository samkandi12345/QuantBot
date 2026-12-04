#!/bin/bash
# ML Signal Generator - Automated Setup & Validation

set -e  # Exit on any error

echo "╔════════════════════════════════════════════════════════════╗"
echo "║   ML Signal Generator - Setup & Validation Script          ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check Python version
echo "Checking Python version..."
python_version=$(python --version 2>&1 | awk '{print $2}')
if [[ "$python_version" < "3.8" ]]; then
    echo -e "${RED}✗ Python 3.8+ required (you have $python_version)${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Python $python_version${NC}"
echo ""

# Step 1: Install dependencies
echo "Step 1: Installing ML dependencies..."
echo "────────────────────────────────────"
pip install -q xgboost scikit-learn joblib pandas
echo -e "${GREEN}✓ Dependencies installed${NC}"
echo ""

# Step 2: Verify imports
echo "Step 2: Verifying module imports..."
echo "────────────────────────────────────"
python -c "import xgboost; print('  ✓ xgboost'); import sklearn; print('  ✓ scikit-learn'); import joblib; print('  ✓ joblib')" || {
    echo -e "${RED}✗ Import failed${NC}"
    exit 1
}
echo ""

# Step 3: Check required files exist
echo "Step 3: Checking project structure..."
echo "────────────────────────────────────"
required_files=(
    "main.py"
    "config/settings.py"
    "strategies/weighted_strategy.py"
    "indicators/indicator_pipeline.py"
    "backtesting/backtester.py"
    "ml_signal_generator.py"
    "strategies/ml_signal_strategy.py"
    "train_ml_model.py"
)

for file in "${required_files[@]}"; do
    if [ -f "$file" ]; then
        echo "  ✓ $file"
    else
        echo -e "${RED}  ✗ $file (missing)${NC}"
        exit 1
    fi
done
echo ""

# Step 4: Create models directory
echo "Step 4: Setting up directories..."
echo "────────────────────────────────────"
mkdir -p models
mkdir -p data_cache
echo -e "${GREEN}✓ Directories ready${NC}"
echo ""

# Step 5: Show next steps
echo "╔════════════════════════════════════════════════════════════╗"
echo "║   Setup Complete! Ready to Train ML Model                  ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""
echo "Next steps:"
echo ""
echo "1. Optional - Quick demo (2-3 min):"
echo "   ${YELLOW}python demo_ml_signal.py${NC}"
echo ""
echo "2. Train ML model (10-20 min):"
echo "   ${YELLOW}python train_ml_model.py${NC}"
echo ""
echo "3. Run the complete India research pipeline:"
echo "   ${YELLOW}python main.py${NC}"
echo ""
echo "4. View the consolidated scan and research data:"
echo "   ${YELLOW}open kanditrades_analysis.csv${NC}"
echo ""
echo "For detailed guide, see: QUICKSTART.md or ML_GUIDE.md"
echo ""

#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 The vertex-splitting authors
# SPDX-License-Identifier: Apache-2.0
# ============================================================
#  install.sh - Install all requirements for the benchmark
#               and test suite.
#
#  Usage:
#      chmod +x install.sh
#      ./install.sh            # uses system pip
#      ./install.sh --venv     # creates & uses a virtual env
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"
USE_VENV=false

#  Parse arguments 
for arg in "$@"; do
    case "$arg" in
        --venv|-v) USE_VENV=true ;;
        --help|-h)
            echo "Usage: $0 [--venv]"
            echo ""
            echo "Options:"
            echo "  --venv, -v   Create and use a Python virtual environment"
            echo "  --help, -h   Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg"
            exit 1
            ;;
    esac
done

#  Detect Python 
PYTHON=""
for candidate in python3 python; do
    if command -v "$candidate" &>/dev/null; then
        PYTHON="$candidate"
        break
    fi
done

if [ -z "$PYTHON" ]; then
    echo " Python not found. Please install Python 3.8+ first."
    exit 1
fi

PY_VERSION=$("$PYTHON" --version 2>&1)
echo " Found $PY_VERSION ($PYTHON)"

#  Virtual environment (optional) 
if $USE_VENV; then
    echo ""
    echo " Setting up virtual environment in $VENV_DIR ..."
    if ! "$PYTHON" -m venv "$VENV_DIR"; then
        echo " Could not create a virtual environment."
        echo " On Debian/Ubuntu, install the venv module first, e.g.: sudo apt install python3-venv"
        echo " (for Python 3.12: sudo apt install python3.12-venv)"
        exit 1
    fi
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
    PYTHON="$VENV_DIR/bin/python"
    PIP="$VENV_DIR/bin/pip"
    echo "    Virtual environment activated"
else
    PIP="$PYTHON -m pip"
fi

#  Upgrade pip 
echo ""
echo "  Upgrading pip ..."
$PIP install --upgrade pip --quiet

#  Install requirements 
echo ""
echo " Installing dependencies from requirements.txt ..."
$PIP install -r "$SCRIPT_DIR/requirements.txt"

#  Verify installation 
echo ""
echo " Verifying installed packages ..."
echo ""

ALL_OK=true

verify_package() {
    local pkg="$1"
    local import_name="$2"
    if "$PYTHON" -c "import $import_name; print(f'    $pkg: {${import_name}.__version__}')" 2>/dev/null; then
        :
    else
        echo "    $pkg: FAILED to import"
        ALL_OK=false
    fi
}

verify_package "networkx"    "networkx"
verify_package "numpy"       "numpy"
verify_package "pandas"      "pandas"
verify_package "matplotlib"  "matplotlib"
verify_package "seaborn"     "seaborn"
verify_package "scipy"       "scipy"
verify_package "scikit-learn" "sklearn"

echo ""

#  Verify project modules can be imported 
echo ""
echo " Verifying project modules ..."
echo ""

verify_module() {
    local module="$1"
    local file="$2"
    if [ -f "$SCRIPT_DIR/$file" ]; then
        if (cd "$SCRIPT_DIR" && "$PYTHON" -c "import $module" 2>/dev/null); then
            echo "    $module ($file)"
        else
            echo "     $module ($file) - import error (check code)"
            ALL_OK=false
        fi
    else
        echo "     $file - file not found"
        ALL_OK=false
    fi
}

[ -f "$SCRIPT_DIR/Liu_Terzi.py" ] && verify_module "Liu_Terzi" "Liu_Terzi.py" || echo "    Liu_Terzi.py (optional third-party baseline) not present"
verify_module "Greedy_Heuristic"           "Greedy_Heuristic.py"
verify_module "Lexicographic_Heuristic"    "Lexicographic_Heuristic.py"
verify_module "runners"                    "runners.py"
verify_module "eval_utils"                 "eval_utils.py"

echo ""

#  Check datasets directory 
echo ""
echo " Checking datasets ..."
echo ""

DATASETS_DIR="$SCRIPT_DIR/datasets/new"
if [ -d "$DATASETS_DIR" ]; then
    DS_COUNT=$(find "$DATASETS_DIR" -name "out.*" 2>/dev/null | wc -l)
    echo "    datasets/new/ found ($DS_COUNT dataset(s) with edge files)"
    # List discovered datasets
    find "$DATASETS_DIR" -name "out.*" 2>/dev/null | while read -r f; do
        ds_name=$(basename "$f" | sed 's/^out\.//')
        echo "      * $ds_name"
    done
else
    echo "     datasets/new/ not found"
    echo "      The benchmark expects local datasets in: $DATASETS_DIR"
    echo "      See DatasetLoader in Real_Data_Experiment.py for the expected layout."
fi

echo ""

#  Summary 
echo ""
if $ALL_OK; then
    echo ""
    echo "    All dependencies installed successfully!"
    echo ""
else
    echo ""
    echo "    Some checks had warnings - see above."
    echo ""
fi

echo ""
echo "Usage examples:"
echo "  python Real_Data_Experiment.py                               # Real-data benchmark"
echo "  python Real_Data_Experiment.py --datasets football polbooks --k-values 2 3"
echo "  python Synthetic_Data_Experiment.py                          # Synthetic G(n,p) benchmark"
echo ""

if $USE_VENV; then
    echo " To activate the virtual environment later:"
    echo "   source $VENV_DIR/bin/activate"
    echo ""
fi

#!/usr/bin/env bash
# Apply the openpi transformers_replace patch (required by PI0Pytorch).
# Revert: pip install --force-reinstall --no-deps transformers==4.53.2
set -euo pipefail
SRC_DIR="$(dirname "$0")/src/openpi/models_pytorch/transformers_replace"
TF_DIR="$(python -c "import transformers, os; print(os.path.dirname(transformers.__file__))")"
cp -r "$SRC_DIR"/* "$TF_DIR"/
python -c "from transformers.models.siglip import check; assert check.check_whether_transformers_replace_is_installed_correctly()"
echo "transformers_replace applied -> $TF_DIR"

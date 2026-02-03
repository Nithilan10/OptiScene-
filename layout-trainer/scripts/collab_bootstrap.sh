#!/bin/bash
set -e
pip -q install -U pip
pip -q install -r requirements.txt
python - <<'PY'
import torch
print(torch.__version__, torch.cuda.is_available())
PY

#!/bin/bash
# Stage 2 com DUAS 5080 - PC do actor (a outra 5080). O train_data/ daqui precisa ser a pasta do PC do
# learner montada por sshfs (README_WIDOWX.md). O actor espera o learner sozinho.
cd "$(dirname "$0")/../.."

echo "Iniciando o actor."
uv run --no-sync main.py --stage stage2 --mode train --role actor \
  --config configs/stage2/tasks/wxai_organize_table.yaml \
  --deployment configs/stage2/deployments/two_5080.yaml

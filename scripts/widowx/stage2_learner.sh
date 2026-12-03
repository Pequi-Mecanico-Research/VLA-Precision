#!/bin/bash
# Stage 2 com DUAS 5080 - PC do learner (pixel-station-2). Rodar antes do stage2_actor.sh.
# A GPU inteira é do learner, então não precisa dividir memória.
cd "$(dirname "$0")/../.."

echo "Iniciando o learner."
uv run --no-sync main.py --stage stage2 --mode train --role learner \
  --config configs/stage2/tasks/wxai_organize_table.yaml \
  --deployment configs/stage2/deployments/two_5080.yaml

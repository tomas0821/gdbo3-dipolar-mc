#!/bin/bash
# After production: single-ion (SPM) sensitivity at the chosen best point, two sign choices (single-model engine runs).
cd /home/tomas/research-current/gdbo3-dipolar-heisenberg-mc-magnetocaloric
PY=~/.venvs/umlip/bin/python
until grep -q "PROD_ALL_DONE" runs/post_grid.log 2>/dev/null; do
  grep -q "grid failed" runs/post_grid.log 2>/dev/null && exit 1
  sleep 30
done
read -r _ JP TH _ < runs/prod_choice.txt
CUDA_VISIBLE_DEVICES="" $PY mc/si_make.py $JP $TH > runs/si_make.log 2>&1
for n in oxide borate; do
  $PY -u mc/engine.py run mc/configs/prod/si_$n.json --out runs/si_$n > runs/si_$n.out 2>&1
done
echo SI_ALL_DONE

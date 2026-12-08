#!/bin/bash
# Single-ion (SPM) sensitivity runs started early, concurrently with the finite-size runs (GPU sampler is latency-bound).
# Replaces post_prod.sh (killed while waiting); signals post_si.sh through post_prod.log when done.
cd /home/tomas/research-current/gdbo3-dipolar-heisenberg-mc-magnetocaloric
PY=~/.venvs/umlip/bin/python
read -r _ JP TH _ < runs/prod_choice.txt
CUDA_VISIBLE_DEVICES="" $PY mc/si_make.py $JP $TH > runs/si_make.log 2>&1
for n in oxide borate; do
  $PY -u mc/engine.py run mc/configs/prod/si_$n.json --out runs/si_$n > runs/si_$n.out 2>&1 &
done
wait
echo SI_ALL_DONE >> runs/post_prod.log

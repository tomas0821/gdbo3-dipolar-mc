#!/bin/bash
# After the single-ion runs: extend the fit grid to Theta_exch = -4.5, -4.3 K (the 576-spin optimum sat on the -4.7 K edge).
cd /home/tomas/research-current/gdbo3-dipolar-heisenberg-mc-magnetocaloric
PY=~/.venvs/umlip/bin/python
until grep -q "SI_ALL_DONE" runs/post_prod.log 2>/dev/null; do sleep 30; done
$PY -u mc/multi.py run mc/configs/stage2_ext.json --out runs/stage2_ext > runs/stage2_ext.out 2>&1
CUDA_VISIBLE_DEVICES="" $PY mc/stage2_score.py runs/stage2_ext/pts > runs/stage2_ext/scores.txt 2>&1
echo EXT_DONE

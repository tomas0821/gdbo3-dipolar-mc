#!/bin/bash
# After the Stage-2 grid: score, pick best + 2 alternates (pre-registered score), generate and run production configs.
cd /home/tomas/research-current/gdbo3-dipolar-heisenberg-mc-magnetocaloric
PY=~/.venvs/umlip/bin/python
until grep -q "\[split\]" runs/stage2_multi.out; do
  if grep -qE "Traceback|Error" runs/stage2_multi.out; then echo "grid failed"; exit 1; fi
  sleep 20
done
CUDA_VISIBLE_DEVICES="" $PY mc/stage2_score.py runs/stage2_multi/pts > runs/stage2_multi/scores.txt 2>&1
PTS=$($PY -c "
import json; s=json.load(open('runs/stage2_multi/pts/scores.json'))
print(' '.join(f\"{x['jp']} {x['th']}\" for x in s[:3]))")
echo "chosen: $PTS" > runs/prod_choice.txt
python3 mc/prod_make.py $PTS >> runs/prod_choice.txt
for c in prod576 fss1296 branch576 fss2304; do
  $PY -u mc/multi.py run mc/configs/prod/$c.json --out runs/$c > runs/$c.out 2>&1
done
echo PROD_ALL_DONE

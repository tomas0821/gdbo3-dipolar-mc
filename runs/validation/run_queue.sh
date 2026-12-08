#!/bin/bash
# Stage-1 validation queue, 3 concurrent GPU streams (kill panel: 3 streams give 2.6x throughput)
cd /home/tomas/research-current/gdbo3-dipolar-heisenberg-mc-magnetocaloric
PY=~/.venvs/umlip/bin/python
( $PY -u mc/validate_static.py V4 V2 > runs/validation/static_V4V2.log 2>&1
  $PY -u mc/engine.py run mc/configs/val_repro_real_pilot.json > /dev/null 2>runs/validation/err_A1.txt
  $PY -u mc/engine.py run mc/configs/val_box443_pilot.json > /dev/null 2>runs/validation/err_A2.txt ) &
( $PY -u mc/engine.py run mc/configs/val_repro_real_T0.json > /dev/null 2>runs/validation/err_B1.txt
  $PY -u mc/engine.py run mc/configs/val_box443_T0.json > /dev/null 2>runs/validation/err_B2.txt
  $PY -u mc/engine.py run mc/configs/val_ideal_dip.json > /dev/null 2>runs/validation/err_B3.txt ) &
( $PY -u mc/engine.py run mc/configs/val_features.json > /dev/null 2>runs/validation/err_C1.txt ) &
wait
echo ALL_DONE

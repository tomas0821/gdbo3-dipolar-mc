#!/bin/bash
# Stage-2 fit grid, ONE GPU stream (3 concurrent streams ran at ~1/4 of single-stream throughput)
cd /home/tomas/research-current/gdbo3-dipolar-heisenberg-mc-magnetocaloric
PY=~/.venvs/umlip/bin/python
$PY -u mc/engine.py run mc/configs/stage2/s2_jpm0.15_thm4.9.json --out runs/stage2/s2_jpm0.15_thm4.9 > /dev/null 2>runs/stage2/err_s2_jpm0.15_thm4.9.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpm0.10_thm4.9.json --out runs/stage2/s2_jpm0.10_thm4.9 > /dev/null 2>runs/stage2/err_s2_jpm0.10_thm4.9.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpm0.20_thm4.9.json --out runs/stage2/s2_jpm0.20_thm4.9 > /dev/null 2>runs/stage2/err_s2_jpm0.20_thm4.9.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpm0.05_thm4.9.json --out runs/stage2/s2_jpm0.05_thm4.9 > /dev/null 2>runs/stage2/err_s2_jpm0.05_thm4.9.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpm0.30_thm4.9.json --out runs/stage2/s2_jpm0.30_thm4.9 > /dev/null 2>runs/stage2/err_s2_jpm0.30_thm4.9.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpp0.00_thm4.9.json --out runs/stage2/s2_jpp0.00_thm4.9 > /dev/null 2>runs/stage2/err_s2_jpp0.00_thm4.9.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpm0.15_thm5.1.json --out runs/stage2/s2_jpm0.15_thm5.1 > /dev/null 2>runs/stage2/err_s2_jpm0.15_thm5.1.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpp0.05_thm4.9.json --out runs/stage2/s2_jpp0.05_thm4.9 > /dev/null 2>runs/stage2/err_s2_jpp0.05_thm4.9.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpm0.15_thm4.7.json --out runs/stage2/s2_jpm0.15_thm4.7 > /dev/null 2>runs/stage2/err_s2_jpm0.15_thm4.7.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpm0.10_thm5.1.json --out runs/stage2/s2_jpm0.10_thm5.1 > /dev/null 2>runs/stage2/err_s2_jpm0.10_thm5.1.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpm0.20_thm5.1.json --out runs/stage2/s2_jpm0.20_thm5.1 > /dev/null 2>runs/stage2/err_s2_jpm0.20_thm5.1.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpm0.40_thm4.9.json --out runs/stage2/s2_jpm0.40_thm4.9 > /dev/null 2>runs/stage2/err_s2_jpm0.40_thm4.9.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpm0.10_thm4.7.json --out runs/stage2/s2_jpm0.10_thm4.7 > /dev/null 2>runs/stage2/err_s2_jpm0.10_thm4.7.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpm0.20_thm4.7.json --out runs/stage2/s2_jpm0.20_thm4.7 > /dev/null 2>runs/stage2/err_s2_jpm0.20_thm4.7.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpm0.05_thm5.1.json --out runs/stage2/s2_jpm0.05_thm5.1 > /dev/null 2>runs/stage2/err_s2_jpm0.05_thm5.1.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpm0.05_thm4.7.json --out runs/stage2/s2_jpm0.05_thm4.7 > /dev/null 2>runs/stage2/err_s2_jpm0.05_thm4.7.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpm0.30_thm5.1.json --out runs/stage2/s2_jpm0.30_thm5.1 > /dev/null 2>runs/stage2/err_s2_jpm0.30_thm5.1.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpp0.00_thm5.1.json --out runs/stage2/s2_jpp0.00_thm5.1 > /dev/null 2>runs/stage2/err_s2_jpp0.00_thm5.1.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpm0.30_thm4.7.json --out runs/stage2/s2_jpm0.30_thm4.7 > /dev/null 2>runs/stage2/err_s2_jpm0.30_thm4.7.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpp0.00_thm4.7.json --out runs/stage2/s2_jpp0.00_thm4.7 > /dev/null 2>runs/stage2/err_s2_jpp0.00_thm4.7.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpp0.05_thm5.1.json --out runs/stage2/s2_jpp0.05_thm5.1 > /dev/null 2>runs/stage2/err_s2_jpp0.05_thm5.1.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpp0.05_thm4.7.json --out runs/stage2/s2_jpp0.05_thm4.7 > /dev/null 2>runs/stage2/err_s2_jpp0.05_thm4.7.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpm0.40_thm5.1.json --out runs/stage2/s2_jpm0.40_thm5.1 > /dev/null 2>runs/stage2/err_s2_jpm0.40_thm5.1.txt
$PY -u mc/engine.py run mc/configs/stage2/s2_jpm0.40_thm4.7.json --out runs/stage2/s2_jpm0.40_thm4.7 > /dev/null 2>runs/stage2/err_s2_jpm0.40_thm4.7.txt
echo ALL_DONE

#!/bin/bash

DEST="/Users/palmamichele/Desktop/toWorkMachineOnly/Research Projects/Beyond Lipschitz/6a8ff1cf4469cbc36d0201bb/experiments"


set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="$SCRIPT_DIR/.venv/bin/python"

osascript <<EOF
tell application "Terminal"
    activate
    do script "cd '$SCRIPT_DIR' && '$PYTHON' mnist.py --seed 0 --epsilon_tr 0.5 --epsilon_te 2 --starting_epsilon_tr 0.01 --num_epochs 10 --nbins_tr 1 --nbins_te 10 --learning_rate 0.05 --dx L1 --dy L1 --clipping_f box_clipping --batch_size 512 --momentum 0" 
    do script "cd '$SCRIPT_DIR' && '$PYTHON' mnist.py --seed 0 --epsilon_tr 0.5 --epsilon_te 2 --starting_epsilon_tr 0.01 --num_epochs 10 --nbins_tr 5 --nbins_te 10 --learning_rate 0.05 --dx L1 --dy L1 --clipping_f box_clipping --batch_size 512 --momentum 0" 
    do script "cd '$SCRIPT_DIR' && '$PYTHON' mnist.py --seed 0 --epsilon_tr 0.5 --epsilon_te 2 --starting_epsilon_tr 0.01 --num_epochs 10 --nbins_tr 1 --nbins_te 10 --learning_rate 0.05 --dx L2 --dy L2 --clipping_f box_clipping --batch_size 512 --momentum 0" 
    do script "cd '$SCRIPT_DIR' && '$PYTHON' mnist.py --seed 0 --epsilon_tr 0.5 --epsilon_te 2 --starting_epsilon_tr 0.01 --num_epochs 10 --nbins_tr 5 --nbins_te 10 --learning_rate 0.05 --dx L2 --dy L2 --clipping_f box_clipping --batch_size 512 --momentum 0" 
    do script "cd '$SCRIPT_DIR' && '$PYTHON' mnist.py --seed 0 --epsilon_tr 0.05 --epsilon_te 0.5 --starting_epsilon_tr 0.01 --num_epochs 10 --nbins_tr 1 --nbins_te 10 --learning_rate 0.05 --dx Linf --dy Linf --clipping_f box_clipping --batch_size 512 --momentum 0" 
    do script "cd '$SCRIPT_DIR' && '$PYTHON' mnist.py --seed 0 --epsilon_tr 0.05 --epsilon_te 0.5 --starting_epsilon_tr 0.01 --num_epochs 10 --nbins_tr 5 --nbins_te 10 --learning_rate 0.05 --dx Linf --dy Linf --clipping_f box_clipping --batch_size 512 --momentum 0"
end tell
EOF

#!/bin/bash
# Offline positive/negative control for brain_registers.py (no OSF, no Hugging Face EEG model).
# Needs the toy run of FinnishEnglishPlatonicAlignment (its tests/make_toy.py + run.py all --name toy ...),
# run from the directory that holds runs/toy and toy/. Usage: bash fake_world.sh /path/to/PlatonicBrain /path/to/FEPA
P=$1/brain_registers.py; F=$2
C="--lens-layer 2 --read-layer 4 --chunks 6"
T="--fepa $F --fepa-run $PWD/runs/toy --n-test 10"
for W in planted negative; do
  extra=$([ $W = planted ] && echo --planted)
  python $P fake --data fake_$W $extra --fake-lm-lens runs/toy
  python $P encode --data fake_$W --fake --out rr --name $W $C
  python $P train --data fake_$W --fake --labels fake_$W/labels.json --out rr --name $W --min-concepts 5 --mix
  python $P lens --data fake_$W --fake --out rr --name $W $C
  python $P transfer --data fake_$W --fake --out rr --name $W $C $T --force
  python $P report --out rr --name $W
done

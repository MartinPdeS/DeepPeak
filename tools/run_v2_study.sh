#!/bin/sh
# Run from a DeepPeak source checkout with the ML extra installed.
set -eu
python_bin="${PYTHON:-python}"
study="${1:-v2-study}"
mkdir "$study"
"$python_bin" tools/train_teacher.py --output "$study/teacher.npz"
for trial in base-0.2 base-0.3 shape-0.2 full-0.2; do
    "$python_bin" tools/train_student.py --mode "${trial%-*}" --ratio "${trial#*-}" --steps 2000 --output "$study/$trial.npz"
done
for ratio in 0.2 0.24 0.26 0.28 0.3; do
    "$python_bin" tools/train_student.py --mode readout --ratio "$ratio" --steps 4500 --output "$study/readout-$ratio.npz"
done
for ratio in 0.24 0.26 0.28; do
    "$python_bin" tools/train_student.py --mode height --ratio "$ratio" --steps 7000 --output "$study/height-$ratio.npz"
done
for name in standard xl tiny; do
    "$python_bin" tools/train_student.py --teacher "$study/teacher.npz" --stress --initial "$name" --steps 7500 --output "$study/student-$name.npz"
done
"$python_bin" tools/train_student.py --mode height --ratio .26 --steps 7500 --calibrated --output "$study/calibrated-0.26.npz"
"$python_bin" tools/evaluate_v2.py --candidates "$study" --teacher "$study/teacher.npz" --output "$study/validation.csv"

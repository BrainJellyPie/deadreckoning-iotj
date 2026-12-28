# Environment for running single scripts from the root folder of the repository: . ./env.sh
export DR_CACHE=${DR_CACHE:-$PWD/cache}      # input data (raw/), fires, test cases, checkpoints
export DR_BUILD=${DR_BUILD:-$DR_CACHE}       # compiled core.c
export PYTHONPATH=$PWD OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export DR_SHARE=0.6                          # evaluation; unset it for train.py, where the duration of the simulated fires is known
mkdir -p "$DR_CACHE" "$DR_BUILD" results/extra

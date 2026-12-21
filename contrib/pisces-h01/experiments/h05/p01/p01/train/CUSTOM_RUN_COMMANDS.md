Use root-owned shared ops/budget.py supervisor and an allocated CPU slot:
 
    PYTHONPATH=/tmp/p01-deps:$PWD python ops/budget.py --name custom_f07_profile --threads 1 --wall 300 --cpu 300 -- bash p01/train/run_custom_profile.sh
 
After actual profile data and parent review, a fixed comparable six-run sequence (three seeds × two architectures) is available:
 
    PYTHONPATH=/tmp/p01-deps:$PWD python ops/budget.py --name custom_f07_3seed --threads 1 --wall 1800 --cpu 1800 -- bash p01/train/run_custom_comparable.sh 2000
 
Adapt requested caps to actual supervisor remaining authorized budget and root scheduling, not independently alter. If a cap stops early, preserve completed checkpoints/durations and report incomplete candidate matrix. Each CLI enforces positive per-run wall/CPU bounds; one extra final minibatch could accrue before stop. Supervisor provides process-level actual CPU/wall/RSS accounting. No GPU, API or network.
 
Development validation occurs at step100, steps divisible by500 and final step, fixed 64 worlds/mode d8. Separate blinded evaluation is only by independent evaluator after locking checkpoint hashes; never let training see secret seed.

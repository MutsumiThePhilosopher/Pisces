# Separate diagnostic after main blind test (no modification of main benchmark)
Problem: main 18-event/4-entity multi-family task has weak memory and chance dynamic prediction.
Can the unchanged GRU64 learn symbol→value binding at all with easier two-entity histories,
more training and independent worlds? Pre-register here: train 4096 worlds, valid 256,
test 512, 8 events, 50 epochs, batch 128, model seeds 11/23/47. Outer task has 4 possible
answers. Entities are randomly assigned distinct public hash buckets; random values and
arbitrary selection after history; corrected state can overwrite earlier values. Use
same core and publicly visible schema, no task-specific solver. New split namespaces and
seed streams never reused from main test. Keep all seeds. Report fixed 0 and 4 tick
readout and zero/first-two frozen/paired cyclic replacement. The criterion for a diagnostic
binding success is mean test accuracy >=70% and >30 percentage points over zero at
fixed 0 ticks. This is NOT the held-out twohop/variable-rule benchmark, does not replace
its negative results, and supplies no evidence of useful latent extra computation.

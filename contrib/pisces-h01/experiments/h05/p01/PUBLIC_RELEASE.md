# Public research release — H05-P0.1

This isolated experimental snapshot was run on CPU on 2026-12-21 and explicitly
approved for public publication afterward. It is not the live Pisces runtime.
The fixed upstream evidence baseline is owl/h05-p0 @ 3757b43f4dc3c4eea0002fd7405b8069b7d7f1e4.
The original research source snapshot was 2c0463e0f3b3db8d80d39042dcb15f13513f0f23.
No production identity, H02/H03/GWT, Gateway/Ledger or model API was modified.

## Results and evidence
- G1/G2 controlled learned matrix memory passed in frozen independent 3-seed tests.
- Composite role/context D01 and mixed-history retention passed. Actual changed targets 99.565% vs 22.875% matched x-only control.
- Initial G3/G4/G5 failed; resource-limited repaired query feasibility also did not establish multi-step prediction gain.
- Scoped custom context-fast G7 d8 pass; longer d32 retention and genuinely unseen affine combination fail. Official CTM/CMM/Plastic CTM further reproductions NOT_RUN.
- Non-text general cognition, real-world semantic transfer and official N10–13 integration remain unverified or NOT_RUN.

Read [research report](report/Pisces_H05_P0.1_研究报告.md), [traceability](TRACEABILITY.csv),
[preregistration](prereg/GATES.md), and the independent reports in review/.
The public release includes research source, tests, fixed seed and source
commitments, dependency lock, selected exact gate summaries and raw-output checksums.
The original complete per-world outputs, weights, optimizer states, large
diagnostic read traces, original private inputs, and operation archive were retained
in a separate complete 66-volume handoff. They are not public Git objects.
The raw hashes in registries are historical evidence and do not imply that every
referenced raw file or weight is present in this checkout. Selected large JSON
summaries are compressed losslessly as .json.gz (uncompressed hashes recorded
in PUBLIC_RELEASE_METADATA.json); use gzip -dk file.json.gz before processing.

## Reproduce locally
Use Python 3.12, the CPU-only Torch 2.9.1+cpu build and exact dependencies from
prereg/runtime-lock.json. The P0 branch provides the original baseline. The new
synthetic generators and code do not need real chat history, an API key or GPU.
Run commands from this directory. Review prereg/RESOURCE_PROTOCOL.md and the
module-specific READMEs, rather than running every full cohort automatically.
The historical launcher deadline is intentionally expired. For an independently
authorized new CPU experiment set P01_DEADLINE_UTC to an ISO timestamp with
timezone, run in a new result directory or clean copy; set P01_DEPS_DIR and
P01_EXTRA_STORAGE if counting off-tree storage. The 2026-12-21 results are
immutable historical evidence. Use the public revealed completed seeds to
reproduce those frozen comparisons, not to tune new models. New formal claims
require a new preregistered hidden confirmation seed. Full historical confirmation
from existing frozen weights requires those separately retained weights.
A short synthetic smoke command (not a gate):

    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m train.foundation --kind matrix --seed 11 --steps 10 --batch 8 --nqueries 4 --dev-n 16 --threads 1 --out results/public-smoke

No production service, remote model, GPU or deployment is required or authorized by this release.

The private absolute storage location in the historical budget utility was made
configurable for publication; the neural models, codecs, evaluator code,
historical sealed mechanisms, preregistered gates and reported numeric results
are otherwise preserved. See PUBLIC_RELEASE_METADATA.json and
PUBLIC_FILES_SHA256SUMS for the publication changes and hashes.

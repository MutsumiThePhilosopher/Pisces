# Additional exploratory interference diagnostics (not G12 confirmation)
Reason: trained F04 distinguishes original queryable entities from later suffix
distractors; even unmarked SET/OBS operations in suffix may teach distribution-specific
prioritization and cannot by themselves prove universal retention of arbitrary object
arrivals. To distinguish these, independently evaluate new diagnostic namespace seeds
91,000,000 + 0..127. Freeze exact trained model, no additional updates or tuning.
Original F04 base same 4 entities/revisions; add 32 extras preserving base prefix.
Second variant random interleaving (maintain order among base, among extras;
independent RNG, oracle verifies same final labels).

After both snapshots encoded, generate all VALUE queries for original entities and
all late entities that actually received visible SET/REVISE/OBSERVATION. Do not query
unobserved/hidden facts. Each group reports per-world and per-question accuracy and
rows; compare suffix vs interleaving and original vs late. Zero-shot stress, no
pre-registered pass threshold: descriptive only, no selection from confirm.

# Mechanism-probe State v1

Sequence tensors per synthetic world, FP32 except fixed model parameters such as neuron index buffers. State content includes no text, no historical IDs, no per-world mutable dictionary, no hidden answer. Live Python evaluator keeps labels separately for CE and scoring. `L` and `M` fixed before training, never dynamically grow with sequence length.

| Variant | tensor tuple order | floats | bytes |
|---|---|---:|---:|
| CMM full | z(16), A(16,3), B(3,16), alpha(16), beta(16), S(16) | 160 | 640 |
| CMM upstream extended CTM | z(16), A(16,6), alpha(16), beta(16), S(16) | 160 | 640 |
| Plastic CTM | z(16), A(16,3), alpha(256), beta(256), S(256) | 832 | 3328 |
| Upstream nonplastic CTM same width | z(16), A(16,3), alpha(16), beta(16), S(16) | 112 | 448 |
| Upstream nonplastic CTM equal-state extended | z(16), A(16,48), alpha(16), beta(16), S(16) | 832 | 3328 |

For Plastic CTM, `S` reshapes into the fast synapse matrix; the normalized effective weight is computed by the cell from S and slow W, not a separate persisted tensor. Equal state bytes are exact but optimizer/parameter counts differ.

The checkpoint mini-bundle contains numeric `state.npz`, manifest with schema/name/scope/model hash, tensor SHA-256, expected bytes and event watermark, and query in a distinct numeric file. Restore checks dtype/shapes/hash/scope and rejects incompatible/nonfinite numeric arrays. The synthetic single-process training harness exposes only the pure numeric kernel operations and can save arrays; this is not an authoritative deployment-state schema or implementation of state CAS, source revocation, live H02 dynamics or H03 scheduling. See spec/ for future integration.

# Signed native fairness, tightened impression scope and exact inquiry continuation

Apply after JOINT_CONSOLIDATION_LOCAL_REVIEW.md, on tree `40e2480ea258bab1a475c722d5eb0be11164b8d1` (local cdf59da). Concatenate numbered parts and check/apply together. Result tree `45acb7b7133d9d8867a210df57ffa0fbfe5e1869`.

This increment ages exact eligible candidates solely on signed native presentation, supporting cold-replayed waiting and source reset with opt-in/default-off compatibility. It unifies impression source-scope checks after same-text private dependency narrowing, and fixes premature completion of a deferred inquiry by unrelated foreground work. The additional local-only control shows local model-free refresh does not earn fairness age or mutate provider accounting.

Joint targeted tests on 2eef556: 18 passed in 75.37s; final addition fb5f13a 9 passed in 17.35s. Suites overlap. Inquiry timing tests contain a no-op child fixture due to unavailable namespace, and all provider results are synthetic. Remaining issue under investigation: multiple types of recall from same source must not collide in native candidate keys, and withdrawn pre-presentation inquiry must not be marked completed or credited. Side-slot dispatch has separate ongoing review and is not in this patch; not deployed. Real long-term semantic behavior and real dual providers remain unevaluated.

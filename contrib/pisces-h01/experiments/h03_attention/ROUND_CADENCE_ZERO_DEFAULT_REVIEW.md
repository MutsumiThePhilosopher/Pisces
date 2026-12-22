# Continuous zero-default round cadence (isolated review candidate)

Parent 1584fb12d1db61e626880fe8357b41aeaa1b87e9 (refined scheduler candidate, public review artifact 398ba9b44eca9443b582441f00245c45a49f73e6).
The three-commit `round_cadence_zero_default_review.mbox` produces 7e8c3dabbf2ea113d13eaaa6852dc529eba091c4, tree cc51083e6eb1a15c8cbd1a4850190a94b9266ed6, following the 1584fb1 candidate. The first commit changes implementation, the next two add fairness test and pin more historical fixtures, no further production edits.

- Default construction moves Limits.rest_seconds and Grant.rest_ms from 300s to zero. New Grant includes explicit zero in its fingerprint. Existing explicit 300s/greater signed grants preserve their exact value and fingerprint; a historic omitted rest_ms field keeps its 300s loader meaning. Limits.narrow still cannot reduce an explicit operator interval. Only zero or previously valid >=300s is valid.
- Existing managed owner, ordinary foreground, window decoder, legacy focus/connected reader, pair residual and epoch/span scope gates accept zero without broadening unrelated authority. A newly authorized span block uses existing operator controls. Existing pair continuation inherits its prior explicit value. Span's narrower old 300-only interval contract expands only to 0 or 300, not arbitrary values. Explicit installed old operator 300 configuration remains in effect until changed by its operator; no live config changed.
- Owner no longer reports a zero-length signed completion as artificial rest. Existing event wait, idle exploration pacing, foreground lease, provider rate interval, ledger, mail arbitration, budget and final revocation unchanged. No new mutable scheduler field, no new lifecycle state. Old manual/inherited delay and explicit legacy rest still use old mail-frontier behavior.

## Results
- New base cadence tests: 5/5, 10.170s (first.log). Real local signed Journal and simulated Host start second eligible activity at same deterministic clock, zero milliseconds; old explicit 300000ms upheld; no eligible task waits positive time then actual signed force; mock provider minimum interval 2000ms still rejects premature request; old serialization/fingerprint identical.
- New fairness test + old shared-permit/role budget test: 2/2, 7.709s (fairness.log). Two simultaneously ready activities got 2:2 starts at same clock, bounded focus lease unchanged.
- Existing signed grant, pair, span, epoch and explicit policy ceiling tests: 22/22, 1.521s (policy-cross.log).
- Existing foreground admission and scoped/global revocation incl independent responder: 9/9, 20.889s (gates.log).
- Existing shadow-state and scheduler equivalence: 6 visible passes before host reconnect (scheduler-cross.log); three remaining dynamic cases reran 3/3, 6.620s (scheduler-dynamic-final.log). Static 65,536 cases are policy combinations, not independent environments.
- Old exact refined base (1584fb1) comparison of the six new cadence cases: 3 control passes, 2 intended assertion failures (old rest_until +300000 and old default policy), one indirect TypeError due to second foreground absent on unchanged clock, red.log. This error is the old forced gap, not evidence of an old runtime crash.
- Historical fixtures expecting 300s explicitly pinned in old cognitiond/managed-direct/failure-boundary/connected/focus, one-wake unified, peer-relay fanout, period-sources and two experiments. Old timing scripts and native managed end-to-end tests not rerun; environment lacks native containment. Changed Python files parse. The first aborted broad cross.log is preserved but not claimed as an additional completed result.

All tests are effect-free synthetic/local; no real API, credentials, deployment or expenditure. Review-only patch, awaiting integration and native live acceptance.


## Reproducing the review

The copy of `round_cadence_zero_default_review.mbox` in this checkout omits the Git mail footer and normalizes empty context lines. Its SHA256 is `3be287b87186415b984adb4bf37408f4ca42996b0fc92895364ecdd5c1fd855b`. The original at `f7f8547` has SHA256 `c5b33c3a5fc79b705b522fd6c8dadde2105c36fd8591e157901281f4a1444ae8`. Both copies produce the same Git tree on the base above.

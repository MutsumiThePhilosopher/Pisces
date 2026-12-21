"""Preserve prereg matrix, emit outcome snapshot. Update evidence only from frozen tests."""
from pathlib import Path
import csv
ROOT=Path(__file__).resolve().parent.parent
P='PARTIAL';Y='PASS';N='NOT_RUN'
stage={
'G0':(P,'16,384/16,384 visible B2 vs independent simulator labels; source/data hash, history-first, independent split, frozen candidates; general semantic/complete preseal audit not established'),
'G1':(Y,'NumPy and Torch three seeds each frozen, independent 512 worlds/condition, F01/F02/F03/nonlast/paired targets 100%; results/confirm_g12*/g12_gate.json'),
'G2':(Y,'NumPy 32 irrelevant drop 0.1302pp; Torch 0pp; 8 entities and 40+ history; scoped suffix protocol. Interleaved diagnostic separate, late-arriving query weaker.'),
'G3':('FAIL','First independent 12-model G35 cohort: new topology recurrent K8−shallow −1.48pp, vs equal compute FF −0.18pp; D03 modest +3.5pp vs K0; no >=5pp complex benefit. Fresh composite memory gates pass; single-seed 600-step D02/D03 feasibility near chance and no stable gain. Full G35 repair NOT_RUN.'),
'G4':('FAIL','First independent G35: F05_COMB K8−K0 −3.21pp CI [−4.57,−1.82], recurrent vs FF −0.18pp, anti-shortcut no positive benefit; actual workspace interventions alter output, not reliable extra reasoning.'),
'G5':('FAIL','Independent fixed elapsed16/K4 idle vs frozen F05+0.31pp, D03+0.11pp, F04 0pp; no >=5pp silent processing benefit; H02 not integrated.'),
'N03':('FAIL','G3/G4 first locked cohort failed, see results/confirm_g35/G35_SUMMARY.json. No original semantic PS06 claim.'),
'N04':(P,'Separate idle path and fixed elapsed/tick implemented, G5 FAIL; authentic H02/real autonomous time control absent.'),
'N08':(P,'Initial G35 dynamic prediction near chance; independent D01 state-conditioned update demonstrates substantial causal advantage, 84.78% overall vs49.14%; third seed below85%. Fresh role+context 4k 3-seed D01 99.674% vs49.626%, actual changed99.565 vs22.875%, context-zero51.432pp drop; G1/G2/D01/MIXED PASS. No reliable future-rule prediction proof.'),
'G7':(Y,'Scoped custom d8 repaired context-fast, fresh independent 3seed new99.821%, old100→99.137% (each <=1.42pp loss), off/swap causal 99.82pp, beats matched GRU/old. Original custom G7 FAIL preserved; d32 old loss7.88pp, truly unseen affine combinations0.03%; official Plastic CTM NOT_RUN.'),
'G6':('NOT_RUN','Official CMM exact source not locally present; positive engineering intervention fixtures only, no authority to download. Simple B5 direct matrix proof captured in G1/G2 and N05 separately.'),
'N06':(P,'Fresh custom context-fast G7 d8 PASS support new+old retention direct P-off/swap; long interference d32 fail and true unseen affine combination fail; official upstream P not run.'),
'PS-09':(P,'Custom repaired G7 d8 learns new binding and preserves old, direct P causal; longer interference and genuine unseen combinations fail; unvalidated real experience skill.'),
'PS-09/mechanism':(P,'Custom P sole persistent state direct off/swap causally changes answers; not original Plastic CTM.'),
'PS-09/behavior':(P,'First G7 FAIL old retention−20.36pp; fresh repaired custom d8 PASS old−0.86pp/new99.82%; d32 retention and generic rule behavior still fail.'),
'PS-09/transfer':('FAIL','Affine unseen action/combination near or below chance; official upstream not tested.'),
'PS-06':('FAIL','Scoped additional recurrent compute did not pass planned complex task G4; genuine nontext state evolves but no approved PS06 behavior yet.'),
'PS-06/mechanism':(P,'G35 query-conditioned read and actual unroll, interventions alter output with same persistent state; no proven cognition gain.'),
'PS-06/behavior':('FAIL','G4/G5 initial confirm FAIL; no repeatable >=5pp superiority.'),
'PS-06/transfer':('FAIL','Heldout topology/TRANSFER near or below matched controls, no reliable benefit.'),
'G8':(P,'closed/AGGREGATE.json: NumPy B5 12/12 representative sealed readouts correct, 3 paired double-correct; G35 29/29 valid sealed representative worlds, 71 readouts; initial shallow warmup infrastructure failure corrected v2; G7 repair 15/15 boundary with 9/15 correct (affine combo old/new_unseen fail); D01 12/12 boundary with weak state seed stale-value error; Composite D01 12/12 boundary, 9/12 behavior; 1024B/2708B active; native preseal path completeness remains PARTIAL.'),
'N01':(P,'Public structured event/query codec, no real semantic encoder/paraphrase/private history.'),
'N02':(Y,'Structured heldout memory: same q/different H 100% pair, whole-state swap original-label 0%, clear/freeze reduced; sealed 12/12, 3 pairs; scope limited.'),
'N05':(P,'Simple trained B5 matrix holds bindings and interference; Independent equal-256B matrix8 four-entity99.886% vs GRU54.395/LSTM54.199; official CMM B-specific gain NOT_RUN.'),
'N07':(P,'8 entity and length40+ OOD within trained 16-code vocabulary; unseen task family not established.'),
'N09':(P,'Actual postseal OS worker and state restore ack before query; 1024B state and declared 2436B basic / 2708B composite active upper; no complete native preseal read auditing.'),
'PS-04':(P,'Across events persistent matrix and causal history state, no production real-time or H02 state.'),
'PS-04/mechanism':(P,'G1/G2/G8 scoped memory mechanism with multiple events, no actual complete cognitive dynamics.'),
'PS-04/behavior':(P,'Synthetic memory correct, no genuine ongoing autonomous behavior.'),
'PS-04/transfer':(P,'8 entity and length OOD only, same visible alphabet.'),
'PS-08':(P,'Strict numerical sealed state in representative synthetic tasks; no true long listening/source-code semantic task.'),
'PS-08/mechanism':(P,'Verified sealed bounded numeric memory, scoped native postseal; preseal limit.'),
'PS-08/behavior':(P,'Representative structured q correct under boundary; authentic PS-08 task not tested.'),
'PS-08/transfer':(P,'Structured entity/length OOD only; real semantic transfer not tested.')
}
with (ROOT/'prereg'/'TRACEABILITY.csv').open(newline='') as f:
 rows=list(csv.DictReader(f));fields=rows[0].keys()
for row in rows:
 if row['id'] in stage:row['status'],row['actual_evidence']=stage[row['id']]
with (ROOT/'TRACEABILITY.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
print('wrote',len(rows),'rows; initial matrix unchanged')

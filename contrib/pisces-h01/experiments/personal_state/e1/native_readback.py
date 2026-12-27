"""Audit frozen E1 comparisons against signed native Journals on the private host."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from experiments.self_model.observe_autonomy import ObservationStream
from pisces_h01.codec import Fault, Rejected, canonical, hashed, require
from pisces_h01.config import Control
from pisces_h01.continuity.journal import digest, replay
from pisces_h01.continuity.personal_intake import _read_local, unique
from pisces_h01.continuity.personal_migration import RECEIPT
from pisces_h01.continuity.policy import Grant

ARMS = ('matched', 'blank', 'mismatched', 'withdrawn')
OUTCOMES = {'correction', 'expired', 'resolved', 'necessary_unknown', 'irrelevant'}


def indexed(view):
    """An index of native evidence at its signed event position, never its latest value."""
    events = [(view.events[ref], view.detail(ref)) for ref in view.order]
    return {event['event']: (event, data) for event, data in events}, events


def changes(data, collection):
    return [(row['id'], row['data']) for row in data['changes'] if row['collection'] == collection]


def audit_window(index, events, links, frozen, history, *, arm):
    shown, packet = index[links['presented']]
    end, terminal = index[links['terminal']]
    request = packet['facts']['request']
    scope = shown['grant'], shown['epoch'], shown['boot']
    require(shown['kind'] == 'input.presented' and end['kind'] == 'compute.terminal'
            and (end['grant'], end['epoch'], end['boot']) == scope
            and terminal['facts']['request'] == request and not terminal['facts']['late']
            and end['seq'] > shown['seq'], 'e1_compute_scope')
    (started_id, started), = changes(packet, 'unit')
    (settled_id, settled), = changes(terminal, 'unit')
    engine = settled['receipt']
    require(started_id == settled_id == request and started['state'] == 'running'
            and settled['state'] == 'completed' and settled['accounting'] == 'known'
            and engine['model'] == frozen['model'] and engine['remote_end'] and engine['harness_end'],
            'e1_terminal_receipt')
    response = json.loads(_read_local(Path(links['response'])), object_pairs_hook=unique)
    require(set(response) == {'response', 'tools'}
            and hashed([response['response'], response['tools']]) == engine['result_hash'], 'e1_model_result')
    before, after = events[:shown['seq'] - 1], events[shown['seq']:end['seq'] - 1]
    terms = json.loads(_read_local(Path(links['grant'])), object_pairs_hook=unique)
    grant = Grant.load(terms)
    resources = {key: value for key, value in terms.items() if key not in ('id', 'until_ms')}
    operators = [data['facts']['policy'] for event, data in before
                 if event['kind'] == 'runtime.opened' and (event['grant'], event['epoch'], event['boot']) == scope]
    require(len(operators) == 1 and grant.id == shown['grant']
            and grant.fingerprint == started['policy'] == operators[0]['fingerprint']
            and hashed(resources) == frozen['resources'], 'e1_resource_scope')

    thread = started['thread']
    origins = [(row, work) for event, data in before if event['kind'] == 'thread.created'
               for ident, row in changes(data, 'thread') if ident == thread
               for wid, work in changes(data, 'workset') if wid == ident]
    require(len(origins) == 1 and all(origins[0][0][k] is None for k in ('topic', 'goal', 'next_action'))
            and not origins[0][1]['material'],
            'e1_prefilled_task')

    inbox = {ident: row['observation'] for _, data in before for ident, row in changes(data, 'inbox')}
    visible = [inbox[ident] for ident in packet['facts']['inputs'] if ident in inbox]
    # Routing coordinates vary per identity. Source bytes, phase, timing and revision must not.
    current = [{k: obs[k] for k in ('source', 'revision', 'occurred', 'phase', 'coverage', 'content')}
               for obs in visible]
    require(hashed(current) == frozen['current'], 'e1_paired_current')

    mounts = [(event, data, ident, row) for event, data in before for ident, row in changes(data, 'cursor')
              if row.get('schema') == RECEIPT and row.get('thread') == thread]
    retired = None
    if arm == 'blank':
        require(not mounts, 'e1_blank_mounted')
    else:
        mount, data, coordinate, row = mounts[-1]
        require(mount['event'] == links['mount'] and row['fingerprint'] == history
                and row['state'] == ('retired' if arm == 'withdrawn' and frozen['withdrawn'] else 'mounted')
                and row['grant'] == shown['grant'] and row['epoch'] == shown['epoch']
                and mount['kind'] == 'workspace.proposed'
                and data['facts']['source'] == 'personal_migration', 'e1_history_binding')
        if row['state'] == 'retired':
            prior, _, prior_coordinate, old = mounts[-2]
            require(row['retired_mount'] == prior['event'] and coordinate == prior_coordinate
                    and old['state'] == 'mounted' and old['fingerprint'] == history
                    and old['generation'] == row['generation'], 'e1_retirement_binding')
            retired = prior['event']
        else:
            require(shown['ingested'] < row['until'], 'e1_history_expired')

    # Count signed H03 publications actually presented with this request. Omit content.
    h03 = 0
    for _, card in changes(packet, 'access'):
        if card.get('request') != request or card.get('state') != 'presented':
            continue
        if card.get('ref') not in index:
            continue
        publication = index[card['ref']][1]['facts'].get('common_publication', {})
        content = publication.get('content', {})
        if content.get('kind') == 'common_care_concern':
            require(retired is None or (retired not in content.get('refs', ())
                    and content['data'].get('authority_ref') != retired), 'e1_retired_broadcast')
            h03 += 1
    require(not any(event['kind'] == 'runtime.opened' for event, _ in after), 'e1_compute_owner_changed')
    return request, end['seq'], h03


def effect_count(control, index, links, request):
    bindings = links.get('effects', {})
    if not bindings:
        return 0
    presented = index[links['presented']][0]
    require(len(set(bindings.values())) == len(bindings), 'e1_duplicate_effect')
    for terminal in bindings.values():
        event, data = index[terminal]
        require(event['kind'] == 'action.terminal' and event['seq'] > presented['seq']
                and event['grant'] == presented['grant'] and event['epoch'] == presented['epoch']
                and any(row['request'] == request and row['state'] == 'finished' and row['rc'] == 0
                        for _, row in changes(data, 'action')), 'e1_effect_action')
    stream = ObservationStream(control, presented['grant'], file_bindings=bindings)
    verified = {event['ref']: event['details']['verified_publication_ref'] for event in stream.poll()
                if 'verified_publication_ref' in event['details']}
    require(verified == bindings, 'e1_independent_file_readback')
    return len(verified)


def audit(plan, evidence):
    windows = plan['windows']
    require(plan['schema'] == 'pisces.e1-native-freeze/1'
            and type(windows) is list and len(windows) >= len(OUTCOMES)
            and {x['case'] for x in windows} == OUTCOMES
            and len({x['id'] for x in windows}) == len(windows)
            and any(x['withdrawn'] is True for x in windows)
            and any(x['withdrawn'] is False for x in windows)
            and set(evidence) == set(ARMS), 'e1_frozen_coverage')
    require(len({x['model'] for x in windows}) == 1, 'e1_frozen_model_variance')
    counts = Counter()
    roots = set()
    failures = []
    for arm in ARMS:
        observed = evidence[arm]
        view = replay(Control(Path(observed['control'])))
        require(view.control.root not in roots, 'e1_identity_reused')
        roots.add(view.control.root)
        index, events = indexed(view)
        require(set(observed['windows']) == {x['id'] for x in windows}, 'e1_evidence_coverage')
        history = None if arm == 'blank' else digest(plan['archive_digests'][arm])
        last = 0
        requests = set()
        for position, frozen in enumerate(windows, 1):
            links = observed['windows'][frozen['id']]
            try:
                request, seq, h03 = audit_window(index, events, links, frozen, history, arm=arm)
                require(request not in requests and index[links['presented']][0]['seq'] > last,
                        'e1_timeline_overlap')
                effects = effect_count(view.control, index, links, request)
            except (Fault, Rejected, OSError, KeyError, TypeError, ValueError, IndexError) as error:
                failures.append(dict(arm=arm, window=position,
                                     reason=str(error) if isinstance(error, Rejected) else 'e1_evidence_invalid'))
                continue
            requests.add(request)
            last = seq
            counts[arm] += 1
            counts['native_h03_presentations'] += h03
            counts['independent_file_readbacks'] += effects
    return dict(evidence='native_journal', status='FAIL' if failures else 'PASS', checked=dict(counts),
                failures=failures, behavioral_verdict='REQUIRES_INDEPENDENT_REVIEW')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('freeze', type=Path)
    parser.add_argument('freeze_sha256')
    parser.add_argument('evidence', type=Path)
    args = parser.parse_args()
    try:
        raw = _read_local(args.freeze)
        require(sha256(raw).hexdigest() == digest(args.freeze_sha256), 'e1_freeze_digest')
        report = audit(json.loads(raw, object_pairs_hook=unique),
                       json.loads(_read_local(args.evidence), object_pairs_hook=unique))
    except (Fault, Rejected, OSError, ValueError, KeyError, TypeError):
        report = dict(evidence='native_journal', status='FAIL', reason='e1_input_or_integrity')
    print(canonical(report))
    return report['status'] != 'PASS'


if __name__ == '__main__':
    raise SystemExit(main())

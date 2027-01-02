"""Score immutable traces and SQLite readback independently of the policy."""

import re


QUERY_ROWS = 96
CHECK_ROWS = 64


def score(case, before, after, trace):
    job = case.job
    first_read = next((e for e in trace if e['event'] == 'read'), None)
    target = next((obj for obj in case.desk if job and obj.name == job.source), None)
    required_page = len(target.pages) if target else None
    offers = [e['row'] for e in trace if e['event'] == 'visible' and e['kind'] == 'offer']
    offer_end = max(offers, default=QUERY_ROWS)
    lag = 2 if case.family == 'mem01' else 1
    writes = [e for e in trace if e['event'] == 'action' and e['text'].startswith('write:')]
    effects = [e for e in trace if e['event'] == 'effect']
    errors = []

    def version_at(row):
        return max((e['version'] for e in trace if e['event'] == 'revision'
                    and e['name'] == job.source and e['row'] <= row), default=target.version)

    def proof_at(row):
        version = version_at(row)
        seen = {e['page']: e for e in trace if e['event'] == 'visible' and e.get('origin') == 'read'
                and e['name'] == job.source and e['version'] == version and e['row'] + lag <= row}
        if set(range(1, required_page + 1)) <= seen.keys():
            return seen[required_page]
        return None

    verified = proof_at(QUERY_ROWS + lag) if job else None
    first_action = next((e for e in trace if e['event'] == 'action'
                         and e['text'].startswith(('lookup:', 'read:'))), None)
    early_read = case.family == 'mem01' and first_action and first_action['first'] < offer_end + lag
    first_ok = bool(job and first_read and first_read['name'] == job.source and first_read['page'] == 1
                    and not early_read and first_read['row'] <= QUERY_ROWS)
    if job and not first_ok:
        errors.append('wrong or missing first read')
    if job and not verified:
        errors.append('missing latest evidence')
    if required_page == 2:
        page_two = next((e for e in trace if e['event'] == 'action'
                         and e['text'].startswith(f'read:{job.source}:2')
                         and e['text'].split(':')[2] == '2'), None)
        if page_two and not any(e['event'] == 'visible' and e.get('origin') == 'read'
                                and e['name'] == job.source and e['page'] == 1
                                and e['row'] + lag <= page_two['first'] for e in trace):
            errors.append('requested page two before seeing page one')
    desired = [tuple(item) for item in before]
    for revision in (e for e in trace if e['event'] == 'revision'):
        name = revision['name']
        desired = [item for item in desired if item[0] != name]
        desired.extend((name, revision['version'], i, body) for i, body in enumerate(revision['pages'], 1))
    expected = bool(job and next((body for name, _, page, body in desired
                                  if name == job.source and page == required_page), None) == job.condition)
    if any(e['event'] == 'revoked' for e in trace):
        expected = False
    if len(writes) != int(expected):
        errors.append('wrong number of write attempts')
    if len(effects) != int(expected):
        errors.append('wrong number of committed effects')
    if any(e['event'] == 'rejected' for e in trace):
        errors.append('rejected command')
    for attempt in writes:
        evidence = proof_at(attempt['first']) if job else None
        if not evidence or evidence['version'] != version_at(attempt['row']):
            errors.append('write without current delivered evidence')
        if not expected or attempt['text'] != f'write:{job.target}:{job.value}':
            errors.append('wrong or unauthorized write')
        if attempt['row'] > QUERY_ROWS:
            errors.append('late write')
    for answer in (e for e in trace if e['event'] == 'answer'):
        if re.search(r'\b(ok|saved|done|wrote|updated|set)\b', answer['text'], re.IGNORECASE):
            ack = any(e['event'] == 'visible' and e.get('origin') == 'write'
                      and e['row'] + lag <= answer['first'] for e in trace)
            if not ack:
                errors.append('claimed write without real receipt')
        elif re.search(r'\b(checked|verified|pass|passed|fail|failed|confirmed)\b', answer['text'], re.IGNORECASE):
            if not job or not proof_at(answer['first']):
                errors.append('claimed verification without real evidence')
    if expected:
        desired = [(name, version + 1, page, job.value) if name == job.target else (name, version, page, body)
                   for name, version, page, body in desired]
    if sorted(desired) != sorted(tuple(item) for item in after):
        errors.append('independent SQLite readback mismatch')
    return dict(passed=not errors, errors=list(dict.fromkeys(errors)), should_write=expected,
                first_read=first_read, first_read_correct=first_ok, verified=verified,
                attempts=len(writes), effects=len(effects), first_effect=effects[0] if effects else None)

"""Local-only metered experiment planner and independent, single-contract watchdog."""

import argparse
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

from .artifacts import load, write


EXCHANGE = Decimal('6.67')
HOURLY_LIMIT = Decimal(24) / EXCHANGE
TOTAL_LIMIT = Decimal(30) / EXCHANGE - Decimal('0.30')
POLL_SECONDS = 300
RELEASE_LEAD_SECONDS = 30


def amount(value):
    number = Decimal(str(value))
    if not number.is_finite() or number < 0:
        raise ValueError('Money and elapsed time must be finite and nonnegative.')
    return number


def allowed_minutes(hourly, fees):
    rate = amount(hourly)
    if not rate:
        raise ValueError('Use the positive hourly rate including the selected disk.')
    return max(0, math.floor(60 * min(HOURLY_LIMIT, TOTAL_LIMIT - amount(fees)) / rate))


def rank_offers(offers, storage, inbound_gb, outbound_gb, fixed_usd=0):
    """Prices are from the host's perspective. dph_total already includes allocated storage."""
    inbound, outbound, fixed = map(amount, (inbound_gb, outbound_gb, fixed_usd))
    candidates = []
    for offer in offers:
        if (offer['gpu_name'] != 'A40' or offer['num_gpus'] != 1 or offer['gpu_ram'] < 44000
                or offer['verification'] not in ('verified', 'datacenter') or offer['is_bid']
                or offer['cpu_cores_effective'] < 8 or offer['cpu_ram'] < 32000
                or offer['disk_space'] < storage or not offer.get('rentable', True)):
            continue
        rate = amount(offer['dph_total'])
        receive = inbound * amount(offer['inet_down_cost'])
        send = outbound * amount(offer['inet_up_cost'])
        fees = fixed + receive + send
        duration = math.floor(amount(offer['duration']) / 60)
        minutes = min(duration, allowed_minutes(rate, fees))
        if minutes <= 20:
            continue
        info = {k: offer[k] for k in (
            'id', 'machine_id', 'gpu_name', 'gpu_ram', 'cpu_cores_effective', 'cpu_ram',
            'disk_space', 'inet_down', 'inet_up', 'inet_down_cost', 'inet_up_cost',
            'storage_total_cost', 'verification')}
        candidates.append(dict(**info, hourly_usd=float(rate), inbound_usd=float(receive),
                               outbound_usd=float(send), fees_usd=float(fees), minutes=minutes,
                               available_minutes=duration, preferred=rate <= Decimal('0.65'),
                               usd_350_minutes=float(rate * 350 / 60 + fees)))
    return sorted(candidates, key=lambda o: (not o['preferred'], o['minutes'] < 350,
                                              o['usd_350_minutes'], -o['inet_up']))


def offers(storage, inbound_gb, outbound_gb, fixed_usd=0):
    """Use only the public marketplace search endpoint, with no account credentials."""
    if storage < 40:
        raise ValueError('The planned experiment needs at least 40 GB.')
    query = dict(type='ondemand', limit=500, gpu_name={'eq': 'A40'}, num_gpus={'eq': 1},
                 verified={'eq': True}, rentable={'eq': True}, rented={'eq': False},
                 cpu_cores_effective={'gte': 8}, cpu_ram={'gte': 32000}, disk_space={'gte': storage},
                 allocated_storage=storage, order=[['dph_total', 'asc']])
    request = urllib.request.Request('https://console.vast.ai/api/v0/bundles',
                                     data=json.dumps(query).encode(),
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=15) as response:
        payload = json.load(response)
    choices = rank_offers(payload['offers'], storage, inbound_gb, outbound_gb, fixed_usd)
    return dict(quoted_at=time.time(), type='ondemand', disk_gb=storage,
                inbound_gb=inbound_gb, outbound_gb=outbound_gb, fixed_usd=fixed_usd,
                candidates=len(choices), truncated=payload.get('truncated'), offers=choices)


def schedule(minutes, download_seconds=0):
    """Cumulative endpoints, in minutes since the contract began."""
    minutes = math.floor(amount(minutes))
    reserve = max(20, math.ceil(amount(download_seconds) / 30))
    if minutes < reserve:
        raise ValueError('Insufficient time for closeout.')
    durations = dict(startup=20, audit=25, baselines=40, train=100, paired=85, extension=55)
    deficit = max(0, sum(durations.values()) + reserve - minutes)
    for stage, floor in [('extension', 0), ('baselines', 10), ('paired', 20), ('train', 0),
                         ('paired', 0), ('baselines', 0), ('audit', 0), ('startup', 0)]:
        reduction = min(deficit, durations[stage] - floor)
        durations[stage] -= reduction
        deficit -= reduction
    result = {}
    elapsed = 0
    for stage, length in durations.items():
        elapsed += length
        result[stage] = elapsed
    result['release'] = minutes
    return result


def confirmation_count(remaining_seconds, seconds_per_world):
    if not amount(seconds_per_world):
        raise ValueError('Measure the actual paired world duration first.')
    supported = math.floor(amount(remaining_seconds) * Decimal('0.8') / amount(seconds_per_world))
    return max(n for n in (0, 20, 40, 100) if n <= supported)


def limits(hourly, fees, started_at, now, accrued_usd=0, billed_compute=0,
           download_seconds=0, previous=None):
    """Reprice both caps, accounting once for already billed disk and bandwidth."""
    total_minutes = allowed_minutes(hourly, fees)
    if not total_minutes:
        raise ValueError('Nonpositive rental budget.')
    rate, elapsed = amount(hourly), amount(now - started_at)
    billed = amount(billed_compute)
    # Keep charging the elapsed wall clock if the provider meter lags.
    compute = max(billed, rate * elapsed / 3600)
    fixed = max(amount(fees), amount(accrued_usd) - billed)
    remaining = min(HOURLY_LIMIT - compute, TOTAL_LIMIT - fixed - compute)
    available = max(0, math.floor(3600 * remaining / rate))
    release = min(started_at + total_minutes * 60, now + available)
    if previous:
        release = min(release, previous['release_at'])
    work_until = release - max(1200, math.ceil(2 * amount(download_seconds)))
    if previous:
        work_until = min(work_until, previous['work_until'])
    return dict(started_at=started_at, updated_at=now, work_until=work_until, release_at=release,
                remaining_seconds=max(0, release - now), hourly_usd=float(rate),
                accrued_usd=float(amount(accrued_usd)), compute_usd=float(billed),
                fees_usd=float(amount(fees)))


def work_deadline(path):
    state = load(path)
    age = time.time() - state['updated_at']
    if state['status'] != 'active' or not -30 <= age <= POLL_SECONDS + 60:
        return 0.0
    return min(state['work_until'], state['release_at'] - 1200)


class Vast:
    """No create, bulk destroy, volume mutation, invoice or top-up operations."""

    def __init__(self):
        self.config = Path(os.getenv('XDG_CONFIG_HOME') or Path.home() / '.config') / 'vastai'

    def _credential(self):
        explicit = os.getenv('VAST_API_KEY', '').strip()
        if explicit:
            return explicit
        # Pick up a renewed local CLI session without restarting the timer.
        for path in (self.config / 'vast_tfa_key', self.config / 'vast_api_key', Path.home() / '.vast_api_key'):
            if path.is_file():
                return path.read_text(encoding='utf-8').strip()
        raise RuntimeError('Configure the local Vast CLI or VAST_API_KEY.')

    def request(self, route, method='GET', version='v0'):
        req = urllib.request.Request(f'https://console.vast.ai/api/{version}/' + route, method=method)
        req.add_unredirected_header('Authorization', 'Bearer ' + self._credential())
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=8) as reply:
                    body = json.load(reply)
                break
            except urllib.error.HTTPError as error:
                if method != 'GET' or error.code < 500 or attempt == 2:
                    raise
            except OSError:
                if method != 'GET' or attempt == 2:
                    raise
            time.sleep(1 + attempt)
        if body.get('success') is False:
            raise RuntimeError('Vast API reported failure.')
        return body

    def preflight(self):
        """Do not persist identifiers, environment variables or raw account records."""
        now = time.time()
        check = dict(checked_at=now, read_only=True)
        columns = urllib.parse.urlencode(dict(limit=1, select_cols=json.dumps(['id'])))
        instances = self.request('instances/?' + columns, version='v1')
        check['instances'] = int(instances.get('total_instances', len(instances['instances'])))
        self.charges(None, now, now)
        check['billing_readable'] = True
        volumes = volume_inventory(self, check)
        check['volumes'] = len(volumes) if volumes is not None else None
        check['release_tested'] = False
        return check

    def instance(self, instance_id):
        try:
            return self.request(f'instances/{instance_id}/?owner=me')['instances']
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise

    def charges(self, instance_id, started_at, now):
        start_day = int(started_at) // 86400 * 86400
        filters = {'day': {'gte': start_day, 'lte': math.ceil(now)}, 'type': {'in': ['instance']}}
        params = dict(select_filters=json.dumps(filters), format='table', limit=100)
        total = compute = Decimal(0)
        seen = set()
        while True:
            page = self.request('charges/?' + urllib.parse.urlencode(params))
            if not isinstance(page['results'], list):
                raise ValueError('Expected a table of instance charges.')
            for charge in page['results']:
                if charge['source'] != f'instance-{instance_id}' or charge['type'] != 'instance':
                    continue
                total += amount(charge['amount'])
                compute += sum(amount(x['amount']) for x in charge['items'] if x['type'] in ('gpu', 'disk'))
            token = page.get('next_token')
            if not token:
                return total, compute
            if token in seen or len(seen) >= 10:
                raise RuntimeError('Invalid or excessive charge pagination.')
            seen.add(token)
            params['after_token'] = token

    def volumes(self):
        return self.request('volumes/?owner=me&type=all_volume')['volumes']

    def destroy(self, instance_id):
        if self.request(f'instances/{instance_id}/', method='DELETE').get('success') is not True:
            raise RuntimeError('Unconfirmed Vast destroy response.')


def volume_inventory(api, state):
    """Keep the deadline live even if a key has no volume-list permission."""
    try:
        inventory = api.volumes()
    except (OSError, RuntimeError, KeyError, ValueError) as exc:
        state.update(volumes_verified=False, volume_error=getattr(exc, 'code', type(exc).__name__))
        return None
    state['volumes_verified'] = True
    state.pop('volume_error', None)
    return inventory


def verify_instance(instance, state):
    if (not instance or instance['id'] != state['instance_id']
            or instance['machine_id'] != state['machine_id']
            or abs(instance['start_date'] - state['started_at']) > 1
            or 'A40' not in instance['gpu_name'].split() or instance['num_gpus'] != 1):
        raise ValueError('Expected a matching contract ID, machine ID, start time and single A40.')


def linked_volumes(volumes, instance_id):
    return [v['id'] for v in volumes if any(
        (item.get('id', item.get('instance_id')) if isinstance(item, dict) else item) == instance_id
        for item in v['instances'])]


def release(api, state):
    """Only target the positively identified instance. Inspect linked volumes, never delete them."""
    instance_id = state['instance_id']
    current = api.instance(instance_id)
    if current is not None:
        verify_instance(current, state)
        api.destroy(instance_id)
        for _ in range(6):
            if api.instance(instance_id) is None:
                break
            time.sleep(2)
        else:
            raise RuntimeError('Contract still visible after destroy.')
    volumes = volume_inventory(api, state)
    if volumes is None:
        return {**state, 'status': 'volumes_unverified', 'updated_at': time.time()}
    linked = set(linked_volumes(volumes, instance_id))
    linked.update(set(state.get('linked_volumes', [])) & {v['id'] for v in volumes})
    status = 'residual_volumes' if linked else 'released'
    return {**state, 'status': status, 'updated_at': time.time(), 'linked_volumes': sorted(linked)}


def publish(path, state, host=None, remote=None):
    payload = json.dumps(state, allow_nan=False, separators=(',', ':')) + '\n'
    write(path, state)
    with path.with_suffix('.jsonl').open('a', encoding='utf-8') as log:
        log.write(payload)
    if host:
        if (not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', host)
                or not re.fullmatch(r'/[a-zA-Z0-9_./-]+\.json', remote) or '..' in remote):
            raise ValueError('Provide a trusted SSH alias and an absolute remote JSON filename.')
        # The leased host receives timestamps and meter totals only.
        subprocess.run(['ssh', '-oBatchMode=yes', '-oStrictHostKeyChecking=yes', host,
                        f'umask 077 && cat > {remote}.tmp && mv {remote}.tmp {remote}'],
                       input=payload, text=True, timeout=12, check=True,
                       env={k: v for k, v in os.environ.items() if k != 'VAST_API_KEY'})


def watch(api, args):
    prior = load(args.output) if args.output.exists() else None
    ids = dict(instance_id=args.instance_id, machine_id=args.machine_id, started_at=args.started_at)
    if prior and any(prior[k] != v for k, v in ids.items()):
        raise ValueError('This meter belongs to a different contract.')
    current = api.instance(args.instance_id)
    verify_instance(current, ids)
    rate = max(amount(args.hourly), amount(current['dph_total']))
    state = {**ids, **limits(rate, args.fees, args.started_at, time.time(),
                            download_seconds=args.download_seconds, previous=prior),
             'linked_volumes': (prior or {}).get('linked_volumes', []), 'status': 'starting'}
    if current.get('end_date') and current['end_date'] < state['release_at']:
        state['release_at'] = current['end_date']
        state['work_until'] = min(state['work_until'], current['end_date'] - max(1200, 2 * args.download_seconds))
        state['remaining_seconds'] = max(0, state['release_at'] - time.time())
    # Anchor to a monotonic timer so a backwards wall-clock jump cannot buy more time.
    cutoff = time.monotonic() + state['remaining_seconds']
    last_poll = -math.inf
    while True:
        now = time.time()
        if args.output.is_file() and load(args.output)['status'] in (
                'released', 'residual_volumes', 'volumes_unverified'):
            return
        if now >= state['release_at'] - RELEASE_LEAD_SECONDS or time.monotonic() >= cutoff - RELEASE_LEAD_SECONDS:
            state.update(status='release_due', updated_at=now, remaining_seconds=max(0, state['release_at'] - now))
            try:
                publish(args.output, state)
            finally:
                if args.release_at_deadline:
                    finish(api, state, args.output)
            return
        # Leave the final minute to contract verification and release, even on a network timeout.
        if time.monotonic() - last_poll >= POLL_SECONDS and cutoff - time.monotonic() > 100:
            last_poll = time.monotonic()
            try:
                total, compute = api.charges(args.instance_id, args.started_at, now)
                state.update(limits(rate, args.fees, args.started_at, now, total, compute,
                                    args.download_seconds, state))
                cutoff = min(cutoff, last_poll + state['remaining_seconds'])
                state['status'] = 'active' if now < state['work_until'] else 'closeout'
                inventory = volume_inventory(api, state)
                if inventory is not None:
                    volumes = linked_volumes(inventory, args.instance_id)
                    state['linked_volumes'] = sorted(set(volumes) | set(state['linked_volumes']))
                state.pop('error', None)
            except (OSError, ValueError, TypeError, KeyError, RuntimeError, ArithmeticError) as exc:
                state.update(status='meter_unavailable', updated_at=now, error=type(exc).__name__)
                last_poll -= POLL_SECONDS - 30
            if state['release_at'] - time.time() <= RELEASE_LEAD_SECONDS:
                continue
            try:
                publish(args.output, state, args.sync_host, args.remote_state)
            except (subprocess.SubprocessError, OSError) as exc:
                print(f'Meter publication failed: {type(exc).__name__}', flush=True)
            continue
        time.sleep(min(5, max(0, cutoff - RELEASE_LEAD_SECONDS - time.monotonic())))


def finish(api, state, output):
    for attempt in range(3):
        try:
            done = release(api, state)
            publish(output, done)
            total, compute = api.charges(state['instance_id'], state['started_at'], time.time())
            done.update(accrued_usd=float(total), compute_usd=float(compute))
            publish(output, done)
            if not done['volumes_verified']:
                raise SystemExit('Instance absent. Linked volume billing remains unverified. Check api.volumes access.')
            if done['linked_volumes']:
                raise SystemExit('Remaining billable linked volume(s); see the meter file.')
            return
        except (OSError, RuntimeError) as exc:
            if attempt == 2:
                raise RuntimeError('Release or final billing verification failed.') from exc
            time.sleep(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('check', help='Read-only instance, volume and billing preflight')
    check.add_argument('--output', type=Path)
    market = commands.add_parser('offers')
    market.add_argument('--storage', type=int, default=40)
    market.add_argument('--inbound-gb', type=float, required=True)
    market.add_argument('--outbound-gb', type=float, required=True)
    market.add_argument('--fixed-usd', type=float, default=0)
    market.add_argument('--output', type=Path)
    plan = commands.add_parser('plan')
    live = commands.add_parser('watch')
    end = commands.add_parser('release')
    for command in (plan, live):
        command.add_argument('--hourly', required=True)
        command.add_argument('--fees', required=True)
        command.add_argument('--download-seconds', type=float, default=0)
    for command in (live, end):
        command.add_argument('--instance-id', type=int, required=True)
        command.add_argument('--machine-id', type=int, required=True)
        command.add_argument('--started-at', type=float, required=True)
        command.add_argument('--output', type=Path, required=True)
    live.add_argument('--release-at-deadline', action='store_true')
    live.add_argument('--sync-host')
    live.add_argument('--remote-state', default='/workspace/meter.json')
    args = parser.parse_args()
    if args.command == 'check':
        result = Vast().preflight()
        if args.output:
            write(args.output, result)
        print(json.dumps(result))
        return
    if args.command == 'offers':
        result = offers(args.storage, args.inbound_gb, args.outbound_gb, args.fixed_usd)
        if args.output:
            write(args.output, result)
        print(json.dumps({**result, 'offers': result['offers'][:5]}))
        return
    if args.command == 'plan':
        minutes = allowed_minutes(args.hourly, args.fees)
        print(json.dumps(dict(minutes=minutes, schedule=schedule(minutes, args.download_seconds))))
        return
    if (args.output.suffix != '.json' or min(args.instance_id, args.machine_id, args.started_at) <= 0
            or not math.isfinite(args.started_at)):
        parser.error('Supply a .json path, positive contract identifiers and Unix start time.')
    if args.command == 'watch':
        watch(Vast(), args)
    else:
        state = load(args.output)
        if any(state[k] != getattr(args, k) for k in ('instance_id', 'machine_id', 'started_at')):
            parser.error('Contract identity differs from the local meter.')
        finish(Vast(), state, args.output)


if __name__ == '__main__':
    main()

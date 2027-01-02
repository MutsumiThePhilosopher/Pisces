"""Offline regression tests for packing and the one-contract timer."""

from decimal import Decimal
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from urllib.error import HTTPError
from unittest.mock import Mock, patch

from multistream.memory.v03 import baseline, budget, bundle


class PlanTests(unittest.TestCase):
    def test_restricted_volume_scope_preserves_billing_and_marks_release_unverified(self):
        denial = HTTPError('https://console.vast.ai/api/v0/volumes/', 401, 'denied', {}, None)
        client = budget.Vast()
        client.request = Mock(return_value=dict(instances=[], total_instances=0))
        client.charges = Mock(return_value=(0, 0))
        client.volumes = Mock(side_effect=denial)
        check = client.preflight()
        self.assertTrue(check['billing_readable'])
        self.assertFalse(check['volumes_verified'])
        self.assertIsNone(check['volumes'])
        client.instance = Mock(return_value=None)
        result = budget.release(client, dict(instance_id=7))
        self.assertEqual(result['status'], 'volumes_unverified')
        self.assertEqual(result['volume_error'], 401)

    def test_disk_included_and_network_directions(self):
        offer = dict(id=2, machine_id=21, gpu_name='A40', num_gpus=1, gpu_ram=46068,
                     cpu_cores_effective=12, cpu_ram=64000, disk_space=711, duration=36000,
                     inet_down_cost=.01, inet_up_cost=.03, inet_down=400, inet_up=560,
                     dph_total=.60, storage_total_cost=.05, verification='verified', is_bid=False)
        options = [offer, dict(offer, id=3, is_bid=True), dict(offer, id=4, num_gpus=2)]
        choices = budget.rank_offers(options, 40, 10, 1, .01)
        self.assertEqual(len(choices), 1)
        self.assertEqual(choices[0]['fees_usd'], .14)
        self.assertEqual(choices[0]['hourly_usd'], .60)
        self.assertEqual(choices[0]['minutes'], 359)

    def test_price_and_reserve(self):
        rates = [0.45, 0.55, 0.60, 0.65, 0.80]
        self.assertEqual([budget.allowed_minutes(rate, 0) for rate in rates], [479, 392, 359, 332, 269])
        self.assertEqual(budget.allowed_minutes(.60, 5), 0)
        self.assertEqual(list(budget.schedule(350).values()), [20, 45, 85, 185, 270, 325, 350])
        self.assertEqual(budget.schedule(300)['extension'], 280)
        self.assertEqual(budget.schedule(350, 1200)['extension'], 310)
        self.assertEqual([budget.confirmation_count(t, 4) for t in (99, 100, 200, 500)], [0, 20, 40, 100])
        for invalid in ('-1', '0', 'NaN', 'Infinity'):
            with self.assertRaises(ValueError):
                budget.allowed_minutes(invalid, 0)

    def test_billing_does_not_double_count_or_extend(self):
        initial = budget.limits(.60, 1.0, 0, 0)
        expected = budget.limits(.60, 1.0, 0, 3600, 1.60, .60, previous=initial)
        self.assertEqual(expected['release_at'], initial['release_at'])
        spike = budget.limits(.60, 1.0, 0, 3600, 2.60, .60, previous=expected)
        self.assertLess(spike['release_at'], initial['release_at'])
        lagged = budget.limits(.60, 1.0, 0, 3900, 0, 0, previous=spike)
        self.assertEqual(lagged['release_at'], spike['release_at'])
        self.assertEqual(lagged['work_until'] + 1200, lagged['release_at'])

    def test_watch_file_is_fresh(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'meter.json'
            now = time.time()
            state = dict(status='active', **budget.limits(.6, .12, now, now))
            budget.publish(path, state)
            self.assertEqual(budget.work_deadline(path), state['work_until'])
            state['updated_at'] -= 370
            budget.publish(path, state)
            self.assertEqual(budget.work_deadline(path), 0)

    def test_contract_only_paging(self):
        with patch.dict('os.environ', VAST_API_KEY='local-test'):
            api = budget.Vast()
        api.request = Mock(side_effect=[
            dict(results=[dict(type='instance', source='instance-95', amount=70)], next_token='more'),
            dict(results=[dict(type='instance', source='instance-9', amount=1.21,
                               items=[dict(type='disk', amount=.1), dict(type='gpu', amount=.9),
                                      dict(type='bwd', amount=.21)])])])
        self.assertEqual(api.charges(9, 1500, 2000), (Decimal('1.21'), Decimal(1)))
        self.assertIn('after_token=more', api.request.call_args.args[0])

    def test_only_bound_contract_can_be_destroyed(self):
        api = Mock()
        state = dict(instance_id=9, machine_id=8, started_at=2000, linked_volumes=[71])
        instance = dict(id=9, machine_id=8, start_date=2000, gpu_name='A40', num_gpus=1)
        api.instance.return_value = dict(instance, machine_id=99)
        with self.assertRaises(ValueError):
            budget.release(api, state)
        api.destroy.assert_not_called()
        api.instance.side_effect = [instance, None, None]
        api.volumes.return_value = [dict(id=71, instances=[]), dict(id=99, instances=[dict(id=10)])]
        self.assertEqual(budget.release(api, state)['linked_volumes'], [71])
        api.volumes.return_value = [dict(id=99, instances=[dict(id=10)])]
        self.assertEqual(budget.release(api, state)['status'], 'released')
        api.destroy.assert_called_once_with(9)

    def test_meter_spike_ends_work_and_releases_only_if_enabled(self):
        with tempfile.TemporaryDirectory() as temp:
            started = time.time() - 10
            args = SimpleNamespace(instance_id=9, machine_id=8, started_at=started,
                                   output=Path(temp) / 'meter.json', hourly=.6, fees=.03,
                                   download_seconds=0, release_at_deadline=True)
            instance = dict(id=9, machine_id=8, start_date=started, gpu_name='A40',
                            num_gpus=1, dph_total=.60)
            api = Mock()
            api.instance.side_effect = [instance, instance, None]
            api.charges.return_value = (4.4, .1)
            api.volumes.return_value = []
            budget.watch(api, args)
            api.destroy.assert_called_once_with(9)
            self.assertEqual(json.loads(args.output.read_text())['status'], 'released')
            self.assertEqual(budget.work_deadline(args.output), 0)


class PackageTests(unittest.TestCase):
    def test_round_trip_filter_and_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'run'
            source.mkdir()
            (source / 'manifest.json').write_text('{}')
            (source / 'model.safetensors').write_bytes(b'base')
            (source / 'private.csv').write_bytes(b'private')
            (source / 'last.pt').write_bytes(b'small checkpoint')
            package = root / 'run.tar'
            destination = root / 'restored'
            receipt = bundle.results(source, package)
            self.assertEqual(receipt['files'], 2)
            self.assertEqual(bundle.extract(package, destination), receipt)
            self.assertEqual(bundle.verify(destination)['version'], receipt['version'])
            self.assertFalse((destination / 'private.csv').exists())
            self.assertFalse((destination / 'model.safetensors').exists())
            (destination / 'manifest.json').write_text('corrupt')
            with self.assertRaises(ValueError):
                bundle.verify(destination)
            package.write_bytes(package.read_bytes().replace(b'small checkpoint', b'wrong checkpoint'))
            with self.assertRaises(ValueError):
                bundle.extract(package, root / 'corrupt')
            self.assertFalse((root / 'corrupt').exists())

    def test_paths(self):
        for name in ['../outside', 'd:/windows', '/absolute', 'folder\\item', 'a//b', 'a/b/..']:
            with self.assertRaises(ValueError):
                bundle._safe_path(name)

    def test_snapshot_mismatch_before_loading(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(baseline, 'ASSETS', Path(temp)):
            manifest = dict(revision='other', base={}, t0={})
            (Path(temp) / 'baseline.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                baseline.assets()


if __name__ == '__main__':
    unittest.main()

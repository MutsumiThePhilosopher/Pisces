"""Check exact stable records and isolate two measured CPU-time fields."""
from hashlib import sha256
import json
from pathlib import Path
import sys

CPU_FIELDS = ('pack_cpu_ns', 'unpack_cpu_ns')


def compare(original, rebuilt):
    signature = json.loads((original / 'stable-signature.json').read_text())
    result = dict(byte_equal=[], cpu_measurements={}, verified_equal_without_cpu_time=False)
    for filename, expected in sorted(signature.items()):
        source, fresh = (path.joinpath(filename).read_bytes() for path in (original, rebuilt))
        assert sha256(source).hexdigest() == expected, filename
        if source == fresh:
            result['byte_equal'].append(filename)
        if filename != 'verified.json':
            assert source == fresh, filename
            continue
        baseline, current = map(json.loads, (source, fresh))
        for field in CPU_FIELDS:
            original_time = baseline['resource_peaks'].pop(field)
            cold_time = current['resource_peaks'].pop(field)
            assert type(original_time) is type(cold_time) is int and min(original_time, cold_time) >= 0, field
            result['cpu_measurements'][field] = dict(original=original_time, cold=cold_time)
        assert baseline == current, 'non-timing result differs'
        result['verified_equal_without_cpu_time'] = True
        result['verified_source_sha256'] = expected
        result['verified_cold_sha256'] = sha256(fresh).hexdigest()
    assert result['verified_equal_without_cpu_time']
    return result


if __name__ == '__main__':
    print(json.dumps(compare(*(Path(arg) for arg in sys.argv[1:])), indent=2, sort_keys=True))

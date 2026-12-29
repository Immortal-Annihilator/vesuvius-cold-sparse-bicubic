"""Compare local read + sparse planning in fresh processes on Linux."""
import argparse
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time
from vc_reader import tifxyz
from check import coordinates, digest, hashes


def child(case, mesh, sparse):
    root = Path(__file__).resolve().parent
    m = json.loads((root / 'sources.json').read_text())[case]
    for axis, meta in m['files'].items():
        f = mesh / f'{axis}.tif'
        if f.stat().st_size != meta['bytes'] or digest(f) != meta['sha256']:
            raise ValueError(f'Original source mismatch: {f.name}')
    if digest(mesh / 'meta.json') != m['meta_SHA256'] or (mesh / 'mask.tif').exists():
        raise ValueError('Original metadata mismatch or unexpected mask.tif')
    t0 = time.perf_counter()
    s = tifxyz.read(str(mesh.resolve()))
    r, c = coordinates(*s.shape)
    arr = s.points_at(r, c, normals=True, tangents=True, cold_sparse=sparse)
    elapsed = time.perf_counter() - t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {'seconds': elapsed, 'peak_rss_KiB': peak, 'hashes': hashes(arr), 'query_count': r.size}
    ref = next(x for x in json.loads((root.parent / 'evidence/stock-api.json').read_text())['results'] if x['name'] == case)
    result['original_stock_hashes_match'] = result['hashes'] == ref['flag_hashes']['True_True']
    print(json.dumps(result))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('case', choices=['P1447-W058', 'P1447-W060', 'P9B-MESHHI'])
    p.add_argument('mesh', type=Path)
    p.add_argument('--child', choices=['default', 'cold_sparse'], help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.child:
        child(a.case, a.mesh, a.child == 'cold_sparse')
        return
    if not sys.platform.startswith('linux'):
        raise RuntimeError('This benchmark uses Linux ru_maxrss (KiB).')
    # The parent and fresh children inherit one CPU. Imports and hash-pinning
    # stay outside each timed interval; hashing warms the local OS cache.
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    results = {'default': [], 'cold_sparse': []}
    ref = None
    for i in range(4):
        for arm in (('default', 'cold_sparse') if i % 2 == 0 else ('cold_sparse', 'default')):
            process = subprocess.run([sys.executable, str(Path(__file__).resolve()), a.case, str(a.mesh.resolve()), '--child', arm], capture_output=True, text=True, check=True, timeout=120)
            result = json.loads(process.stdout)
            if ref is None:
                ref = result['hashes']
            if result['hashes'] != ref:
                raise RuntimeError('Output mismatch across fresh processes')
            results[arm].append(result)
    medians = {arm: {k: statistics.median(x[k] for x in values) for k in ('seconds', 'peak_rss_KiB')} for arm, values in results.items()}
    print(json.dumps({'case': a.case, 'cpu': cpu, 'results': results, 'medians': medians}, indent=2))


if __name__ == '__main__':
    main()

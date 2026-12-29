"""Time cold-loaded and warm planning queries using a patched VC Reader build."""
import argparse
import json
import os
from pathlib import Path
import statistics
import time
import numpy as np
from vc_reader import tifxyz
from check import coordinates, digest, hashes, same


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('case', choices=['P1447-W058', 'P1447-W060', 'P9B-MESHHI'])
    p.add_argument('mesh', type=Path)
    a = p.parse_args()
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    root = Path(__file__).resolve().parent
    m = json.loads((root / 'sources.json').read_text())[a.case]
    for axis, meta in m['files'].items():
        f = a.mesh / f'{axis}.tif'
        if f.stat().st_size != meta['bytes'] or digest(f) != meta['sha256']:
            raise ValueError(f'Original source mismatch: {f.name}')
    if digest(a.mesh / 'meta.json') != m['meta_SHA256'] or (a.mesh / 'mask.tif').exists():
        raise ValueError('Original metadata mismatch or unexpected mask.tif')
    s = tifxyz.read(str(a.mesh.resolve()))
    r, c = coordinates(*s.shape)
    xyz, valid = s.xyz, s.valid.astype(np.uint8)
    def fresh():
        return tifxyz.Surface(xyz, mask=valid)
    def query(surf, sparse):
        return surf.points_at(r, c, normals=True, tangents=True, cold_sparse=sparse)
    reference = query(fresh(), False)
    if not same(reference, query(fresh(), True)):
        raise RuntimeError('Sparse/default output mismatch')
    warm = fresh()
    query(warm, False)
    times = {'default': [], 'cold_sparse': [], 'warm_default': []}
    for i in range(6):
        for sparse in ((False, True) if i % 2 == 0 else (True, False)):
            obj = fresh()
            t = time.perf_counter()
            out = query(obj, sparse)
            elapsed = time.perf_counter() - t
            if not same(reference, out):
                raise RuntimeError('Output mismatch')
            times['cold_sparse' if sparse else 'default'].append(elapsed)
        t = time.perf_counter()
        out = query(warm, False)
        times['warm_default'].append(time.perf_counter() - t)
        if not same(reference, out):
            raise RuntimeError('Warm output mismatch')
    print(json.dumps({'case': a.case, 'query_count': r.size, 'hashes': hashes(reference), 'seconds': times, 'medians_seconds': {k: statistics.median(v) for k, v in times.items()}}, indent=2))


if __name__ == '__main__':
    main()

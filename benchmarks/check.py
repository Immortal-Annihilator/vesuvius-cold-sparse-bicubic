"""Check exact sparse/default bicubic geometry on original meshes."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from vc_reader import tifxyz


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def hashes(arrays):
    return [hashlib.sha256(a.tobytes(order='C')).hexdigest() for a in arrays]


def coordinates(h, w):
    q = []
    for r in range(0, h - 1, 64):
        for c in range(0, w - 1, 64):
            r1, c1 = min(r + 64, h - 1), min(c + 64, w - 1)
            q.extend([(r, c), (r, c1), (r1, c), (r1, c1), ((r + r1) * .5, (c + c1) * .5)])
    a = np.array(q, dtype=np.float32)
    return np.ascontiguousarray(a[:, 0][None]), np.ascontiguousarray(a[:, 1][None])


def same(a, b):
    return len(a) == len(b) and all(x.shape == y.shape and x.dtype == y.dtype and x.tobytes(order='C') == y.tobytes(order='C') for x, y in zip(a, b))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=['P1447-W058', 'P1447-W060', 'P9B-MESHHI'])
    parser.add_argument('mesh', type=Path, help='local original tifxyz directory')
    parser.add_argument('--stock', action='store_true', help='run unpatched build (stock checks only)')
    parser.add_argument('--full', action='store_true', help='compare all inter-cell (.375,.625) query positions in blocks')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    m = json.loads((root / 'sources.json').read_text())[args.case]
    for axis, meta in m['files'].items():
        p = args.mesh / f'{axis}.tif'
        if p.stat().st_size != meta['bytes'] or digest(p) != meta['sha256']:
            raise ValueError(f'Original source mismatch: {p.name}')
    if digest(args.mesh / 'meta.json') != m['meta_SHA256'] or (args.mesh / 'mask.tif').exists():
        raise ValueError('Original metadata mismatch or unexpected mask.tif')
    s = tifxyz.read(str(args.mesh.resolve()))
    h, w = s.shape
    r, c = coordinates(h, w)
    actual = {'case': args.case, 'shape': [h, w], 'planning_count': r.size, 'flag_hashes': {}}
    for normals, tangents in ((False, False), (True, False), (False, True), (True, True)):
        a = s.points_at(r, c, normals=normals, tangents=tangents)
        actual['flag_hashes'][f'{normals}_{tangents}'] = hashes(a)
        if not args.stock:
            b = s.points_at(r, c, normals=normals, tangents=tangents, cold_sparse=True)
            if not same(a, b):
                raise RuntimeError('Sparse/default output mismatch')
    expected = next(x for x in json.loads((root.parent / 'evidence/stock-api.json').read_text())['results'] if x['name'] == args.case)
    actual['original_stock_hashes_match'] = actual['flag_hashes'] == expected['flag_hashes']
    if args.full:
        chunks = []
        for r0 in range(0, h - 1, 64):
            r1 = min(r0 + 64, h - 1)
            rr, cc = np.meshgrid(np.arange(r0, r1, dtype=np.float32) + .625, np.arange(w - 1, dtype=np.float32) + .375, indexing='ij')
            a = s.points_at(rr, cc, normals=True, tangents=True)
            if not args.stock and not same(a, s.points_at(rr, cc, normals=True, tangents=True, cold_sparse=True)):
                raise RuntimeError(f'Sparse/default mismatch in rows {r0}:{r1}')
            chunks.append({'r0': r0, 'r1': r1, 'hashes': hashes(a)})
        actual['full_hashes'] = chunks
        actual['original_stock_full_hashes_match'] = all(a['hashes'] == b['hashes'] and a['r0'] == b['r0'] and a['r1'] == b['r1'] for a, b in zip(chunks, expected['full_fractional_rows_chunks'])) and len(chunks) == len(expected['full_fractional_rows_chunks'])
    print(json.dumps(actual, indent=2))


if __name__ == '__main__':
    main()

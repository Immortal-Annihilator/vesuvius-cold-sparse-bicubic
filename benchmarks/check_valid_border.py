"""Check real valid exterior grid boundaries on the P0175A S009 mesh."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from vc_reader import tifxyz
from check import digest, hashes, same


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mesh', type=Path, help='local directory containing original x/y/z TIFFs')
    p.add_argument('--stock', action='store_true')
    a = p.parse_args()
    root = Path(__file__).resolve().parent
    m = json.loads((root / 'valid-border-source.json').read_text())
    axes = []
    for ax in 'xyz':
        n = f'{ax}.tif'
        f = a.mesh / n
        if f.stat().st_size != m[n]['bytes'] or digest(f) != m[n]['sha256']:
            raise ValueError(f'Original source mismatch: {n}')
        with Image.open(f) as im:
            axes.append(np.array(im, dtype=np.float32))
    xyz = np.stack(axes, axis=-1)
    valid = np.isfinite(xyz).all(axis=2) & (xyz >= 0).all(axis=2)
    if xyz.shape != (135, 95, 3) or not valid.all():
        raise ValueError('Expected original fully valid 135 × 95 grid.')
    s = tifxyz.Surface(xyz, mask=valid.astype(np.uint8))
    h, w = valid.shape
    q = []
    def positions(last):
        z, top, half = np.float32(0), np.float32(last), np.float32(.5)
        neg = np.nextafter(z, np.float32(-np.inf))
        pos = np.nextafter(z, np.float32(np.inf))
        hi0 = np.nextafter(top, np.float32(-np.inf))
        hi1 = np.nextafter(top, np.float32(np.inf))
        return (neg, z, pos, half, top - half, hi0, top, hi1)
    for x in np.arange(2 * w - 1, dtype=np.float32) * .5:
        q.extend((y, x) for y in positions(h - 1))
    for y in np.arange(2 * h - 1, dtype=np.float32) * .5:
        q.extend((y, x) for x in positions(w - 1))
    for x in (np.nan, np.inf, -np.inf, np.float32(-1), np.float32(-1e20), np.float32(1e20)):
        q.extend(((x, w // 2), (h // 2, x), (x, x)))
    rc = np.asarray(q, np.float32)
    if rc.shape != (3682, 2):
        raise ValueError('Unexpected query roster.')
    rr, cc = np.ascontiguousarray(rc[:, 0][None, :]), np.ascontiguousarray(rc[:, 1][None, :])
    finite = np.isfinite(rc).all(axis=1)
    inside = finite & (rc >= 0).all(axis=1) & (rc <= np.asarray([h - 1, w - 1], np.float32)).all(axis=1)
    edge = inside & ((rc == np.float32(0)) | (rc == np.asarray([h - 1, w - 1], np.float32))).any(axis=1)
    categories = {'exact_parameter_border': edge, 'strict_parameter_inside': inside & ~edge, 'finite_parameter_outside': finite & ~inside, 'nonfinite_parameter': ~finite}
    result = {}
    for n, t in ((False, False), (True, False), (False, True), (True, True)):
        base = s.points_at(rr, cc, normals=n, tangents=t)
        if not a.stock and not same(base, s.points_at(rr, cc, normals=n, tangents=t, cold_sparse=True)):
            raise RuntimeError('Sparse/default output mismatch')
        v = base[1].reshape(-1)
        if v[~inside].any():
            raise RuntimeError('Accepted out-of-bounds point')
        result[f'{n}_{t}'] = {'hashes': hashes(base), 'valid_by_category': {k: int(v[mask].sum()) for k, mask in categories.items()}}
    linear = hashes(s.points_at(rr, cc, normals=True, tangents=True, interpolation='linear'))
    if not a.stock:
        try:
            s.points_at(rr, cc, normals=True, tangents=True, interpolation='linear', cold_sparse=True)
        except ValueError:
            pass
        else:
            raise RuntimeError('Accepted linear sparse query')
    expected = json.loads((root.parent / 'evidence/independent-valid-border.json').read_text())['stock']
    print(json.dumps({'query_count': len(rc), 'source_XYZ_SHA256': hashlib.sha256(xyz.astype('<f4').tobytes()).hexdigest(), 'query_RC_F32_SHA256': hashlib.sha256(rc.astype('<f4').tobytes()).hexdigest(), 'bicubic': result, 'linear_default_hashes': linear, 'original_stock_hashes_match': result == expected['bicubic'] and linear == expected['linear_default_hashes']}, indent=2))


if __name__ == '__main__':
    main()

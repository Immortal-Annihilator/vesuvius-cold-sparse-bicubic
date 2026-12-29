# Sparse bicubic geometry queries for VC Reader

VC Reader's bicubic `Surface.points_at` prepares nine float32 derivative values per stored vertex on the first query. Sparse planning operations may need only a few points from a large tifxyz grid. This patch adds `cold_sparse=True`, which computes the four relevant cell-corner derivatives from their original 4 × 4 neighborhood and evaluates the existing Hermite interpolator directly.

## Results

The output positions, validity masks, normals and both tangents matched bit for bit at 4,760,032 inter-cell positions and 6,020 sparse planning positions across three real meshes. All four normal/tangent flag combinations and the default linear pathway were checked. A separate native replay verified the 6,020 planning points and 110,278 naturally invalid perimeter, nonfinite and out-of-bounds inputs. A fourth, fully valid authored PHerc0175A S009 mesh (135 × 95 vertices) exercised clipped boundary derivatives: stock and sparse outputs matched across all flags for 3,682 positions, including 932 accepted true border points and 1,816 accepted interior points; 925 finite outside and 9 nonfinite inputs were rejected.

| Mesh | Cold loaded surface, default → sparse | Cold speedup | Warm default | Local read + query, default → sparse | Peak RSS reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| PHerc1447 w058 | 82.53 → 0.740 ms | 111.6× | 0.252 ms | 131.94 → 50.13 ms | 48.5% |
| PHerc1447 w060 | 79.18 → 0.810 ms | 97.8× | 0.261 ms | 137.95 → 50.02 ms | 48.9% |
| PHerc0009B high mesh | 1.592 → 0.01635 ms | 97.4× | 0.00747 ms | 19.47 → 17.15 ms | 5.34% |

Linux x86-64 CPU-only tests, pinned to one logical CPU (Python 3.12.16, NumPy 2.3.5, GCC 14.2; optimized native compilation with `-O3 -std=gnu++20`). Loaded-surface timing excludes loading and construction of the Surface; six alternating pairs. Read + query uses four alternating fresh-process pairs on a warm local filesystem, with import and source-hash verification outside the timer. Peak RSS includes import. Default remains faster for repeated/warm queries; use the opt-in for small cold batches rather than dense or repeated sampling.

## Install and use

The patch is tested at [Villa commit 78180bea4](https://github.com/ScrollPrize/villa/tree/78180bea4f664f1013445639daded9939ec523f7/vc_reader). Apply it from the root of a clean checkout and build VC Reader using its [upstream instructions](https://github.com/ScrollPrize/villa/tree/78180bea4f664f1013445639daded9939ec523f7/vc_reader#readme). Keep stock and patched builds in separate environments:

```sh
patch --dry-run -F0 -p1 < /path/to/patches/cold-sparse-bicubic.patch
patch -p1 < /path/to/patches/cold-sparse-bicubic.patch
```

```python
import numpy as np
from vc_reader import tifxyz

surface = tifxyz.read('local/mesh.tifxyz')
rows = np.array([[10.25, 30.75]], dtype=np.float32)
cols = np.array([[20.5, 40.25]], dtype=np.float32)
points, valid, normals, col_tangents, row_tangents = surface.points_at(
    rows, cols, normals=True, tangents=True, cold_sparse=True
)
```

The opt-in accepts bicubic interpolation only. It also applies to the C++ `Surface::pointsAtSparseBicubic` method. The ordinary `points_at` call retains its existing behavior. The patch also applies without fuzz to main at [c82f1a9](https://github.com/ScrollPrize/villa/tree/c82f1a99488f2143cff24b4feeeb8143bcfa3f22); the performance and binary tests above use the pinned older revision.

## Reproduction

`benchmarks/sources.json` specifies the original geometry URLs, sizes and exact SHA-256 digests. Obtain those four files per mesh from their publishers subject to their own terms and place each in a local tifxyz directory. The harness accesses existing local files only. Select the corresponding case and use the patched environment:

```sh
python benchmarks/check.py P9B-MESHHI /path/to/meshhi --full
python benchmarks/time_query.py P1447-W058 /path/to/w058/tifxyz
python benchmarks/time_whole.py P1447-W058 /path/to/w058/tifxyz
python benchmarks/check_valid_border.py /path/to/PHerc0175A_t275_s009.tifxyz
```

The fourth command uses the three original TIFFs listed in `benchmarks/valid-border-source.json` and requires Pillow. It reproduces actual clipped-edge/corner parity. The first command verifies the source files and compares all output bytes between sparse and default. `--full` also checks the fixed fractional position in every inter-cell location. `--stock` omits sparse calls for a stock build. Exact hash agreement with the recorded stock result is also reported; compiler/platform differences may affect float output. `time_query.py` reports local loaded-surface/default/warm timings over six alternating pairs. `time_whole.py` repeats the four alternating fresh-process pairs on Linux, reporting local read + query and peak RSS. The original measurements and all trial results are provided in `evidence/`, together with the original API results.

## License

MIT. Upstream VC Reader is distributed under the MIT license; its copyright notice is retained in `LICENSE`. Geometry inputs retain their publishers' data terms.

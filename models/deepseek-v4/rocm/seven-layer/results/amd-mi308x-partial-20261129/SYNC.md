# Partial N4/N5 package (MI308X)

Stopped formal LCC on user request. This package contains only completed correctness evidence and small JSON receipts. Model weights are not included.

## Completed
- N1 baseline CORRECTNESS_PASS + lccsmoke 3/3 (run `20261128T122243Z-fe28868d`)
- N4 fixed 57/57 + copy 3/3 CORRECTNESS_PASS
- N5 fixed 57/57 + copy 3/3 CORRECTNESS_PASS + EP4-vs-EP1 19/19
- Run `20261129T013431Z-1cfa0196` (image `sha256:f452445c…`, recipes `41fb789`, RL-Kernel `6ed557bb`)

## Not included / incomplete
- N4/N5 formal LCC (stopped during N4 LCC update-1)
- Full five-group matrix, W&B offline, final acceptance ZIP

## Host paths
- Work root: `/mnt/raid0/huxie/dsv4-7l-n4n5-20261128`
- Full runs remain on host under `runs-N/`; this package is the reviewable subset.

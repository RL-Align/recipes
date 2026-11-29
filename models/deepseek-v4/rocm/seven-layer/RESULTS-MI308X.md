# MI308X partial run (2026-11-28/29)

Host: 8× MI308X (gfx942, 80 CU). Kernel `6ed557bb`, verl `31290b9a`. Formal LCC stopped on request.

| Group | Fixed | Copy 3/3 | Target | Notes |
| --- | --- | --- | --- | --- |
| N1 | PASS | PASS | lccsmoke PASS | run `20261128T122243Z-fe28868d` |
| N4 | PASS | PASS | LCC stopped mid update-1 | run `20261129T013431Z-1cfa0196` |
| N5 | PASS | PASS | LCC not started | EP4-vs-EP1 19/19 PASS |

Deviations: flattened base image; MI308X ≠ historical MI300X; copy/LCC request bytes not fully verified vs historical locks.

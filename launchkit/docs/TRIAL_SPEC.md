# Matterhorn trial specification (CP4) — separate from the full run

**Purpose:** before authorizing a full-run cap (85 node-hours for mock-0: an authorization cap,
not an expected cost), show on 2 positions that
the qualified kit reads the v3.0.6 inputs correctly, runs with the kit runtime, and that the
full-run topology fits its walltime. The trial does not validate science.

## Trial run

| Item | Value (PI confirms the [SCIENCE] rows at CP4) |
|---|---|
| Kit | `finder/2lpt-v1-kit.1` (installed, Gate-A PASS) |
| [SCIENCE] mock / variant | mock-0 / `matterhorn-124` |
| [SCIENCE] catalogs | `--qsocat-name zcat.fits --truth-name hcd_truth_cat.fits` (BAL: `bal_cat.fits`) |
| Window | `[174:176)`, half-open: position indices **174 and 175 only** (healpix 382, 383 for mock-0, N = 1264); `--trial 174:176` |
| Topology | N2xW8, 1 node, `-q debug -t 00:30:00`; no downstream |
| Run root | `/pscratch/sd/j/jibancat/finder-2lpt-v1_v3.0.6_mock-0_matterhorn-124_<YYYYMMDD>_trial` |
| Cost cap | 0.5 node-hours |

## Trial acceptance (all required; any failure → STOP, no full run)

| ID | Check |
|---|---|
| T1 | the job is `COMPLETED 0:0` |
| T2 | runtime record passes the same conditions as Gate-A A11 (compute node, kit libcerf mapped, compiled Voigt, no home paths, `main-2.3.1`) |
| T3 | no Voigt fallback and no traceback / MemoryError / oom-kill / segfault in any log (Gate-A A12) |
| T4 | inputs read as expected: the log's catalog count equals the zcat row count recorded at CP0 (1,609,589 for mock-0); both healpix files processed; the spectra file HDUs are B/R/Z with WAVELENGTH 2751/2326/2881 |
| T5 | outputs have the reference schema: processed h5 dataset names and dtypes equal the Gate-A reference's; slice catalog columns equal the reference slice catalogs' |
| T6 | resolved settings equal the 2LPT-1 baseline (`RESOLVED_SETTINGS.txt` hash equals Gate A's) |
| T7 | timing fits: from the task logs, seconds per spectrum `s`; for the full run, projected per-job time = `s` × (spectra in that job's 192 positions) / 32 tasks, using per-healpix QSO counts in 2.0<z<4.25 from the zcat (from RA/DEC at nside 16 if the zcat has no pixel column). Every job must project to ≤ 75 % of the walltime (9 h of 12 h). Otherwise STOP: a topology change needs the PI |

T4 and T7 are read by the coordinator from the trial outputs, the input catalogs and the logs
(login node, read-only). The result goes on the control board with the numbers.

## Conditions to start the full run (all required, checked by the coordinator)

1. Trial PASS (T1–T7).
2. Identity unchanged: same kit commit and install checksum; the full run's config differs from
   the trial's only in `NERSC_NTASKS`, `KIT_LAUNCH_*`, `KIT_EXPECT_JOBS` and `RUN_NAME`/`OUTDIR`.
3. Input freeze: `HEALPIX_LIST_SHA256`, `SPECTRA_STAT_FINGERPRINT` and catalog hashes in the
   full run's `INPUT_MANIFEST.txt` equal the trial's (computed with `--hash-catalogs` in both).
4. Budget: the CP4 authorization covers the full-run cap (85 node-hours, from the plan line of
   `stage_and_launch.sh`) on top of node-hours already committed in the queue. The 85 is an
   authorization cap, not an expected cost.

## Full-run acceptance (separate)

All `EXPECT_JOBS` finder jobs `COMPLETED 0:0`; downstream passes all its gates (completeness of
N positions, where every position without an h5 must have zero quasars in the finder's own
2.0 < z < 4.25 selection — no count limit, `bin/absentee_gate.py`, kit.2 / PI ruling 3(a); Voigt/log audit, FITS contract, `CODECMT`);
one runtime record per finder job passes the A11 conditions; measured node-hours (`sacct`) are
recorded; `deliver.sh` copies and verifies; the board is updated. Then STOP for the PI (CP5).

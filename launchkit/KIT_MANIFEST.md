# Manifest and provenance specification — finder-2lpt-v1

What is pinned, where each record is written, and what a run must carry to be reproducible.
Pinned values live in `pins.env` (machine-readable); this file explains them.

## 1. Pinned identities

| Item | Pin | Source of truth | Checked by |
|---|---|---|---|
| Science commit | `891db990dfc5a1a80f1e9581ac8fa884cb3225a8` | Git; tag `finder/2lpt-v1` (CP2) | stage: staged tree vs `provenance/SOURCE_GIT_BLOBS.txt` (666 blobs) |
| Mirror checksum list | `5a961422…` (sha256 of `SHA256SUMS`, 682 entries) | mirror | stage, install self-check, static QA |
| Model `models/phase2_result.h5` | `5e7a2691…` | mirror `SHA256SUMS` | same |
| PW50k DLA grid | `4e09f5a9…` | mirror | same |
| PW50k sub-DLA grid | `3b9ce85e…` | mirror | same |
| `catalog.mat`, `los_catalog`, `dla_catalog` | `35ae81f1…`, `a5e65d4e…`, `54c9d939…` | mirror | same |
| `_voigt.so` (build product, not in Git) | `fc6699ef…` | mirror | stage; in-job `runtime_env.sh` |
| Launcher `launch_nersc.sh` | `6ddac0cb…` | 891db99 | stage |
| Hardened wrapper | sha256 `c4e1e175…`, Git blob `ab621f3b…` | kit (by content; blob first appeared in `d5df0ee`) | stage, `install_kit.sh` |
| `libcerf.so.2.5` | `c10b8b12…` (the 2024-09-28 build formerly loaded from the PI's home) | kit `lib/` | stage, in-job |
| Software stack | `desi_environment.sh main-2.3.1` (Python 3.13.12, NumPy 2.3.5) | DESI | in-job record |
| Gate-A reference | `SHA256SUMS` sha256 `09e1ca76…` (11 files) | `references/pilotM_mock-1_v2.8.5_20260907` | `gate_a_compare.py` A0 |

## 2. Kit identity

- **Before Gate A:** commit K + install checksum. `install_kit.sh` writes `KIT_COMMIT` and
  `INSTALL_MANIFEST.sha256` (sha256 of every installed file); the install checksum is the sha256 of
  that manifest. `kit_identity` re-verifies the manifest and refuses writable files on every use.
- **After Gate A PASS:** `finder/2lpt-v1-kit.1 → K`, plus the CFS link `launchkits/finder-2lpt-v1-kit.1 → kit-<sha12>`.
  kit.2 (CP5 recovery): `finder/2lpt-v1-kit.2 → K3` after its own Gate A and `tests/test_absentee_gate.sh` PASS.
- Every change produces a new K and a new install folder. Pure `*.md` / control-board text
  changes need no new Gate A. Any script, config, pin, manifest-logic, runtime, library or wrapper
  change needs requalification (a new Gate A). PI ruling D4, CP2, 2026-12-03.

## 3. Per-run records (in `<run root>/provenance/`, copied to CFS with the run)

| File | Written by | Content |
|---|---|---|
| `<RUN>.env` | stage | the exact config sourced by the launcher |
| `INPUT_MANIFEST.txt` | stage | campaign: N, healpix list hash, size+mtime fingerprint of every spectra file, catalog size/mtime/sha256. Gate A: sha256 of zcat and the two spectra files |
| `RESOLVED_SETTINGS.txt` | stage | 36 science knobs (= 2LPT-1 baseline) |
| `RESOLVED_PATHS.txt` | stage | artifact/input/plumbing paths |
| `STAGED.env` | stage | science SHA, KIT_COMMIT, install checksum, mirror pin, config/manifest/wrapper/launcher hashes, topology, EXPECT_POSITIONS, EXPECT_JOBS, cost cap |
| `LAUNCH.log`, `FINDER_JOB_IDS.txt`, `DOWNSTREAM_JOB_ID.txt`, `LAUNCH.env` | stage `--submit` | submission output, job IDs, cap vs authorized node-hours, committed node-hours before submit |
| `outputs/logs/runtime_env_<job>_<host>.txt` | `runtime_env.sh` in every job | host, job, kit identity, stack versions, LD/PYTHONPATH, `ldd _voigt.so`, mapped libcerf, Voigt owner |
| `outputs/BASELINE.env` | frozen launcher | resolved settings as the launcher saw them |
| `FINDER_STATE_AUDIT.txt`, `DOWNSTREAM.env`, resume summaries | downstream | Slurm-state gate, completeness, Voigt/log audit, catalog hash |
| `ABSENTEE_GATE.txt` | downstream (kit.2) | one line per position without an h5: pixel, fibermap targets, quasars in the finder's selection; verdict (no count limit) |
| `failed_downstream_<job>/` (`ATTEMPT.env`, `ATTEMPT.sha256`, the failed attempt's generic-name records) | `recover_downstream.sh --submit` | the failed downstream attempt, preserved read-only; its job-named logs stay in place and are hashed here |
| `RECOVERY.env`, `RECOVERY_OUTPUTS_BEFORE.txt` | `recover_downstream.sh --submit` | D3-amendment checks, recovery kit identity, failed and new downstream job IDs, size+mtime list of the finder outputs before the rerun |
| `gate_a/GATE_A_REPORT.{json,md}` | `gate_a_compare.py` | Gate-A verdict and every check |
| `DELIVERY.env` | `deliver.sh` | destination, file count, bytes, sha256 of the delivered `SHA256SUMS` |

## 4. Input freeze (v3.0.6 is a shared tree that others can write)

The trial and the full run of a mock each record `INPUT_MANIFEST.txt`. The full run may start
only if its `HEALPIX_LIST_SHA256`, `SPECTRA_STAT_FINGERPRINT` and catalog hashes equal the trial's.
Any difference: STOP and report.

## 5. Durable layout on CFS

```
finder-2lpt-v1/
├── references/pilotM_mock-1_v2.8.5_20260907/     CP1a, read-only (done)
├── launchkits/kit-<sha12>/                        CP2, read-only (+ finder-2lpt-v1-kit.1 link after PASS)
├── control/CONTROL_BOARD.md, history/, evidence/  CP2 on
├── validation/gate-a/<RUN>/{outputs,provenance}/  CP3
└── production/qq_desi_y5_v3.0.6/mock-<N>/<variant>/<RUN>/
        bundle/       delivered catalog, README, BASELINE.env, SHA256SUMS, diagnostics/
        processed/    processed-spectra-16-*.h5, slice catalogs, combined_dlacat.fits
        provenance/   all run records, finder and Slurm logs
        SHA256SUMS    source-side hashes of every file above
```

Every delivered folder is read-only (`a-w`) and has no group write. Nothing is ever delivered
over an existing folder.

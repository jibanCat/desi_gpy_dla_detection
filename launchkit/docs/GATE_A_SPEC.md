# Gate A specification — the only blocking gate

**Question:** does the installed candidate kit K, on today's Perlmutter, reproduce the frozen
finder's deterministic output bit for bit, using the kit's own runtime (kit libcerf, compiled
Voigt, no home-directory dependency)?

## Run

| Item | Value |
|---|---|
| Kit | installed `launchkits/kit-<sha12>/` of commit K (never a draft, never HOME) |
| Input | `/global/cfs/cdirs/desicollab/mocks/lya_forest/develop/lyacolore_2lpt/qq_desi_y3/v2.8.5/mock-1/loa-124` (read-only; same files as the reference's `/global/cfs/projectdirs/desi/...` alias) |
| Window | `[174:176)`, half-open: position indices 174 and 175 only = healpix 383, 384 (199 sightlines: 114 + 85) |
| Topology | N2xW8, 1 node, `-q debug -t 00:30:00` — identical to the reference |
| Config | `config/gate_a_v285_mock1.env` (science chain = `2lpt1_nersc_v1.env`) |
| Run root | `/pscratch/sd/j/jibancat/finder-2lpt-v1_gateA_v2.8.5_mock-1_<YYYYMMDD>` |
| Cost cap | 0.5 node-hours |
| Reference | `references/pilotM_mock-1_v2.8.5_20260907/` (job 58040617, 2026-09-07) |

## Procedure

1. `stage_and_launch.sh --gate-a --date D --submit --authorized-node-hours 0.5` (CP3 authorization).
2. After the job ends, on a login node:
   ```bash
   bash -c 'set +u; source /global/cfs/cdirs/desi/software/desi_environment.sh main-2.3.1 >/dev/null
            PYTHONNOUSERSITE=1 python -I $KIT/bin/gate_a_compare.py --run <run root>'
   ```
   The report goes to `<run root>/provenance/gate_a/`.
3. `bash $KIT/bin/deliver.sh --kind validation --run <run root>` → `validation/gate-a/<RUN>/`.
4. Update the control board. PASS or FAIL, STOP for the PI.

## Pass criteria (all gated; bitwise = byte equality, NaN payloads included; no tolerance)

| ID | Check |
|---|---|
| A0 | reference `SHA256SUMS` matches its pin and all 11 files verify |
| A1 | run identity: science SHA, non-draft KIT_COMMIT, wrapper and launcher hashes equal the reference's, topology start=174,end=176,window=2 |
| A2 | `BASELINE.env` equals the reference's on every key except `CODE_COMMIT/BRANCH/DIRTY` and `OUTDIR` (`MOCKDIR`, `QSOCAT` compared after resolving aliases) |
| A3 | the single finder job is `COMPLETED 0:0` |
| A4 | processed h5 set is exactly {383, 384} |
| A5 | h5 schema: dataset names, shapes, dtypes and file attributes equal |
| A6 | h5 deterministic fields bitwise, all rows: `target_ids`, `z_qsos`, `snrs`, `snrs_blue`, `log_likelihoods_no_dla`, `log_priors_no_dla`, `log_posteriors_no_dla`, `log_priors_dla` (all columns), `min_z_dlas`, `max_z_dlas`, and the one-DLA column of `log_likelihoods_dla`, `log_posteriors_dla`, `sample_log_likelihoods_dla` |
| A8–A9 | slice catalogs present with identical schema; `Z_QSO`, `SNR_FOREST`, `SNR_REDSIDE`, `LOGP_NULL` bitwise per shared `TARGETID` |
| A10 | per-file spectra counts (114, 85) and catalog-read counts (1,214,748 read; 920,850 in 2.0<z<4.25) equal |
| A11 | runtime record from the compute node: job ID matches, host `nid*`, kit identity matches STAGED, kit on CFS under `launchkits/`, mapped libcerf = kit copy, no home paths (LD_LIBRARY_PATH, sys.path, mapped libraries), `voigt_owner VoigtProfile` with 0 fallback warnings, `main-2.3.1`, `PYTHONNOUSERSITE=1` |
| A12 | no Voigt fallback warning and no traceback / MemoryError / oom-kill / segfault in any finder or Slurm log |

**Recorded, not gated** (non-deterministic: unseeded multi-DLA SIR resampling): `MAP_z_dlas`,
`MAP_log_nhis`, both error arrays, `detection_flags`, `model_posteriors`, `p_dlas`, `p_no_dlas`,
`base_sample_inds`, catalog sightline sets and absorber counts.

## Outcomes

- kit.2 (CP5 recovery, 2026-12-05): the same Gate A requalifies `finder/2lpt-v1-kit.2`; its PASS
  actions are the same with `kit.2` in place of `kit.1`, plus `tests/test_absentee_gate.sh` PASS.
- **PASS:** only the actions the CP3 authorization names: annotated tag `finder/2lpt-v1-kit.1 → K`,
  push of that one tag, CFS link `launchkits/finder-2lpt-v1-kit.1 → kit-<sha12>`, validation record,
  board update. Then STOP for CP4.
- **FAIL:** STOP. No science change, no kit edit, no retry. K, its install and the branch stay as
  they are; the board marks the kit FAILED; the report goes to the PI. A fix is a new K and a new
  CP1b → CP2 → CP3 cycle.

## Static self-test (CP1b, done)

`gate_a_compare.py --self-test` compares the reference with itself: A0, A4–A6, A8–A10, A12 PASS
(26/26 h5 field checks, 8/8 catalog column checks). It exercises the comparison code on the real
files; it is not a Gate-A result.

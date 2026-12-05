# finder-2lpt-v1 launch kit

Runs the frozen GP-DLA finder (`891db990dfc5a1a80f1e9581ac8fa884cb3225a8`, tag `finder/2lpt-v1`)
on the 2LPT v3.0.6 Matterhorn mocks, so that a collaborator can reproduce a run from a
read-only, checksummed kit. The kit changes **no** science: source, model, grids, prior catalogs
and `_voigt.so` come from the frozen CFS mirror, verified file by file and blob by blob.

**Status: candidate kit K (CP2).** Committed on `release/finder-2lpt-v1` and installed read-only;
not yet qualified. Until Gate A passes, any run record must say *"unqualified kit"*. Until Gate B
passes: *"collaborator portability not yet demonstrated"*.

## Identity rules

| What | Identity |
|---|---|
| Science | `891db99` = tag `finder/2lpt-v1` (created at CP2). Never modified. |
| Kit | commit **K** on `release/finder-2lpt-v1` (descends from `891db99`; its diff against `891db99` touches `launchkit/` only) **plus** the install checksum (`sha256` of `INSTALL_MANIFEST.sha256`) |
| Qualified kit | `finder/2lpt-v1-kit.1 → K`, created only after Gate A PASS, only if the CP3 authorization names it. `finder/2lpt-v1-kit.2 → K3` (CP5 recovery, 2026-12-05): kit.1 plus the absentee gate and the downstream-only recovery path; requalified by a new Gate A and `tests/test_absentee_gate.sh` |
| Any change | new commit → new install folder. Pure `*.md` / control-board text changes need no new Gate A; any script, config, pin, manifest-logic, runtime, library or wrapper change needs a new Gate A (PI ruling D4, CP2). Tags never move. Installed kits are never edited. |
| Not production states | `desi_y3` HEAD, `origin/nersc_production` HEAD, any HBI/CDDF branch. `d5df0ee` is cited only as the commit that introduced wrapper blob `ab621f3b`. |

## What the kit adds to the frozen launcher (and why)

| Piece | File | Why |
|---|---|---|
| Write guard (S1) | `bin/kit_guard.sh` | deny shared inputs, mirror, `DLA/2lpt/`, 2LPT-200 and pilot roots, the preserved reference; allow only `finder-2lpt-v1_*` scratch roots and the campaign CFS `production/`, `validation/`, `launchkits/`; refuse existing roots. Canonical paths, so aliases cannot bypass it. |
| Runtime environment | `bin/runtime_env.sh` | pinned `main-2.3.1` (plain `main` lacks `np.in1d`); kit `libcerf.so.2.5` (the historical build lived in the PI's home); home paths stripped; in-job proof that the compiled Voigt and the kit libcerf are loaded |
| Hardened wrapper | `slurm/submit_desi_mock_nersc.hardened.sh` | byte-identical to blob `ab621f3b` (exit status propagated); carried by content, never by cherry-picking `d5df0ee` |
| Per-mock config | `bin/make_mock_config.py` | one v3.0.6 mock per call; N derived once with the finder's own rule; science choices are required arguments |
| Settings gate | `bin/resolved_settings.sh` | resolved science knobs must equal `2lpt1_nersc_v1.env` in a clean **and** the submitter's environment |
| Stage / submit | `bin/stage_and_launch.sh` | dry-run by default; stage/submit only from an installed kit; submit only under a PI-authorized node-hour figure |
| Downstream | `bin/downstream_batch.sh` | the mirror's pipeline with per-mock job/position counts, kit runtime, no CFS delivery |
| Absentee gate (kit.2) | `bin/absentee_gate.py` | a position without an h5 passes only if its pixel has zero quasars in the finder's own selection (2.0 < z < 4.25 and TARGETID in the pixel's fibermap); no count limit (PI ruling 3(a)) |
| Downstream-only recovery (kit.2) | `bin/recover_downstream.sh` | D3 amendment: rerun the downstream alone only if every finder job completed 0:0, outputs and provenance verify, and the failed attempt is preserved unchanged; dry-run by default; one per run |
| Durable copy | `bin/deliver.sh` | xfer-QOS copy to the campaign CFS area; source hashes verified at destination; read-only; atomic |
| Gate A | `bin/gate_a_compare.py`, `config/gate_a_v285_mock1.env`, `docs/GATE_A_SPEC.md` | bitwise comparison with the preserved historical reference |
| Trial | `docs/TRIAL_SPEC.md` | acceptance conditions for the Matterhorn trial, separate from the full run |
| Install | `bin/install_kit.sh` | CP2 only |
| Control board | `control/CONTROL_BOARD.md` | initial source; the live board is `$CAMPAIGN_CFS_ROOT/control/CONTROL_BOARD.md` from CP2 on |
| QA | `tests/static_qa.sh`, `tests/test_guard.sh`, `tests/test_absentee_gate.sh` | read-only static checks; explicit empty-pixel acceptance/rejection test (kit.2) |

## Where things are written

| Location | Who writes | When |
|---|---|---|
| shared inputs (`/global/cfs/cdirs/desicollab/mocks/...`) | nobody | never |
| frozen mirror, `DLA/2lpt/`, 2LPT-200 and pilot roots | nobody | never |
| `$CAMPAIGN_CFS_ROOT/references/` | CP1a only (done 2026-12-03, read-only) | never again |
| `$CAMPAIGN_CFS_ROOT/launchkits/kit-<sha12>/` | `install_kit.sh` | CP2 |
| `$CAMPAIGN_CFS_ROOT/control/` | coordinator | from CP2, after every task/submission/result/Git change/budget update |
| `$CAMPAIGN_CFS_ROOT/validation/gate-a/<RUN>/` | `deliver.sh --kind validation` | CP3 |
| `$CAMPAIGN_CFS_ROOT/production/qq_desi_y5_v3.0.6/mock-<N>/<variant>/<RUN>/` | `deliver.sh --kind production` | CP4+ after QA |
| `/pscratch/sd/<u>/<user>/finder-2lpt-v1_<RUN>/` | `stage_and_launch.sh`, finder jobs, downstream | CP3+ |
| collaborators | their own `$PSCRATCH` only (Gate B); never the campaign CFS area | — |

## Use (after CP2 installation; every step needs its own PI authorization)

```bash
KIT=/global/cfs/cdirs/desicollab/users/jibancat/DLA/finder-2lpt-v1/launchkits/kit-<sha12>
# clean login shell: no conda, no DESI env loaded, PYTHONPATH unset or /opt/nersc/pymon

# CP3 Gate A (cap 0.5 node-hours)
bash $KIT/bin/stage_and_launch.sh --gate-a --date YYYYMMDD                       # dry-run first
bash $KIT/bin/stage_and_launch.sh --gate-a --date YYYYMMDD --submit --authorized-node-hours 0.5
# after the job: compare on a login node, then deliver the record (see docs/GATE_A_SPEC.md)

# CP4 trial, then full run (science choices are explicit)
COMMON="--campaign --mock 0 --variant matterhorn-124 --qsocat-name zcat.fits --truth-name hcd_truth_cat.fits --date YYYYMMDD"
bash $KIT/bin/stage_and_launch.sh $COMMON --trial 174:176 --submit --authorized-node-hours 0.5   # [174:176) = indices 174, 175 only
bash $KIT/bin/stage_and_launch.sh $COMMON --submit --authorized-node-hours 85
sbatch -A desi -q xfer -t 12:00:00 --chdir=<run root> --export=ALL,KIT_ROOT=$KIT \
       $KIT/bin/deliver.sh --kind production --run <run root>                    # after QA

# kit.2: downstream-only recovery of a run whose finder jobs all completed 0:0 (D3 amendment)
bash $KIT/bin/recover_downstream.sh --run <run root>                                    # dry-run first
bash $KIT/bin/recover_downstream.sh --run <run root> --submit --authorized-node-hours 1
```

`--authorized-node-hours` is the figure in the PI's written authorization: a cap, not an expected
cost. The kit refuses a run whose cap (nodes × time limit, downstream included) is larger. It does
not authorize anything.

## Static QA (CP1b)

```bash
bash launchkit/tests/static_qa.sh      # read-only; no files written; sbatch/squeue shadowed
```

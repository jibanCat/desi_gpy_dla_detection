# finder-2lpt-v1 production control board

> **This board records state. It never authorizes anything.** Each stage starts only on the
> PI's explicit, written authorization for that stage, cited in the history with its date.
> Approval of one checkpoint never implies approval of the next.
>
> Live copy (from CP2): `/global/cfs/cdirs/desicollab/users/jibancat/DLA/finder-2lpt-v1/control/CONTROL_BOARD.md`.
> This copy is the initial source, frozen in kit commit K at CP2 (2026-12-03). From CP2 on, the
> live copy above is authoritative: it carries K's SHA, the install checksum and every later state.
> Update the live copy after every checkpoint task, Slurm submission, PASS/FAIL/cancellation,
> completed run, Git/tag change, and material budget change.
> History is append-only: completed states are never rewritten.

**Last updated:** 2026-12-03 · **Current stage:** CP2 approved, in progress (see the live board) · **Next:** CP3 (not authorized)

## 1. Flowchart

```mermaid
flowchart TD
    classDef done fill:#dff3df,stroke:#2e7d32,color:#1b3d1d;
    classDef current fill:#fff4cc,stroke:#b07d00,stroke-width:2px,color:#3d2c00;
    classDef pending fill:#f4f4f4,stroke:#8a8a8a,color:#333;
    classDef decision fill:#e8eefc,stroke:#3a5bbf,color:#14245c;
    classDef stop fill:#fbe0e0,stroke:#a52a2a,color:#5c1010;
    classDef side fill:#ffffff,stroke:#9a9a9a,stroke-dasharray:4 3,color:#555;

    subgraph EVID["Evidence only: not Matterhorn production, no edge into the campaign"]
        E1["2LPT-200 early-development run<br/>PSCRATCH root + DLA/2lpt/mock-200<br/>left exactly where it is"]:::side
    end

    S["891db99 frozen science<br/>tag finder/2lpt-v1 (created at CP2)"]:::done
    CP0["CP0 alignment<br/>read-only — DONE 2026-12-03"]:::done
    CP1a["CP1a Gate-A reference preserved<br/>references/pilotM_mock-1_v2.8.5_20260907<br/>read-only — DONE 2026-12-03"]:::done
    CP1b["CP1b drafts in HOME worktree<br/>static QA 42/42 — DONE 2026-12-03"]:::done
    D2{{"PI: approve CP2?<br/>approved 2026-12-03, rulings D1–D8"}}:::done
    CP2["CP2 branch release/finder-2lpt-v1 from 891db99<br/>launchkit-only commit K, push named refs<br/>install kit-SHA12 read-only; board v1"]:::current
    D3{{"PI: authorize Gate A (CP3)?<br/>incl. PASS-time tag + push + CFS link"}}:::decision
    GA{"Gate A on installed K<br/>v2.8.5 mock-1, positions 174..176<br/>bitwise vs reference; cap 0.5 nh"}:::pending
    STOP["STOP<br/>evidence to PI; no science change,<br/>no kit edit, no retry"]:::stop
    TAG["finder/2lpt-v1-kit.1 → K<br/>+ CFS link + validation record"]:::pending
    GB["Gate B: collaborator portability<br/>own scratch only; non-blocking"]:::side
    D4{{"PI: authorize CP4<br/>science choices + trial + full-run cap"}}:::decision
    TR{"Trial: mock-0 matterhorn-124<br/>2 positions, debug; T1–T7"}:::pending
    FULL["Full run mock-0<br/>7 jobs + downstream; cap 85 nh"]:::pending
    QA["QA → deliver.sh (xfer)<br/>hashes verified; measure node-hours"]:::pending
    D5{{"PI: CP5 batch<br/>c_obs, reserve R, batch size,<br/>walltime cap, science target"}}:::decision
    B["one bounded batch<br/>each run: freeze check → full run → QA → deliver"]:::pending
    FINISH(["COMPLETE or BUDGET HOLD"]):::pending
    SH["gp_dla_finder shadow lane<br/>parallel, never blocks"]:::side
    NULL["optional null run, matterhorn-0<br/>separate authorization"]:::side

    S --> CP0 --> CP1a --> CP1b --> D2 --> CP2 --> D3 --> GA
    CP1a -.->|reference| GA
    GA -->|FAIL| STOP
    GA -->|PASS| TAG --> D4 --> TR
    TAG -.-> GB
    TR -->|FAIL| STOP
    TR -->|PASS| FULL --> QA --> D5
    D5 -->|authorized| B --> QA
    D5 -->|target met or no budget| FINISH
    D4 -.-> SH
    D5 -.-> NULL
```

## 2. Git / version

| Ref | Points to | State |
|---|---|---|
| science commit | `891db990dfc5a1a80f1e9581ac8fa884cb3225a8` | frozen; never modified |
| `finder/2lpt-v1` | `891db99` | created at CP2 (annotated) |
| `release/finder-2lpt-v1` | branch from `891db99` | created at CP2 |
| kit commit K | descends from `891db99`; diff against it touches `launchkit/` only | the commit that contains this file; its SHA is on the live board |
| kit install | `launchkits/kit-<sha12>/` + install checksum | CP2; path and checksum on the live board |
| `finder/2lpt-v1-kit.1` | K, after Gate-A PASS | **not created** (CP3, only if named) |
| wrapper provenance | blob `ab621f3b`, introduced by `d5df0ee` | provenance only, not a code state |
| not production states | `desi_y3` HEAD, `origin/nersc_production` HEAD, HBI/CDDF branches | excluded |

## 3. NERSC storage

| Role | Path | State |
|---|---|---|
| shared input (read-only, path-guarded) | `/global/cfs/cdirs/desicollab/mocks/lya_forest/develop/lyacolore_2lpt/qq_desi_y5/v3.0.6` | never written |
| Gate-A input (read-only, path-guarded) | `.../qq_desi_y3/v2.8.5/mock-1/loa-124` | never written |
| `jibancat` CFS root | `/global/cfs/cdirs/desicollab/users/jibancat` | — |
| campaign root F | `.../users/jibancat/DLA/finder-2lpt-v1` | created 2026-12-03 (CP1a), `drwxr-s---` |
| Gate-A reference | `F/references/pilotM_mock-1_v2.8.5_20260907` | 24 MB, 11 files + SHA256SUMS + REFERENCE.md, read-only |
| launch kits | `F/launchkits/` | created at CP2 |
| control | `F/control/` | created at CP2 (live board) |
| validation / production | `F/validation/`, `F/production/` | not created |
| PSCRATCH run roots | `/pscratch/sd/j/jibancat/finder-2lpt-v1_*` | none |
| current run | — | none |
| 2LPT-200 (early development, evidence only) | `/pscratch/sd/j/jibancat/nersc_prod_2lpt200_v1_20260908`, `DLA/2lpt/mock-200/2lpt200_loa124_v1` | untouched; guard-denied |
| collaborator outputs | their own `$PSCRATCH` (Gate B); never F | — |

## 4. Compute budget (`desi` user share, Iris)

| Quantity | Value |
|---|---|
| remaining (Iris, read 2026-12-03; PI planning value) | **342.5 node-hours** |
| reserve R | PI decision (CP5) |
| observed node-hours per production mock (c_obs) | none yet (2LPT-200's 34.4 is early-development evidence) |
| spent by this campaign | 0 |
| committed in queued/running jobs (nodes × time limit) | 0 |
| caps of the next authorizable runs | Gate A 0.5 · trial 0.5 · full mock-0 85 (incl. downstream 1) — authorization caps, not expected costs |
| remaining usable | 342.5 − R − committed |
| additional runs affordable | not computed until c_obs is measured at CP4 |

`N_next = floor((B_rem − C_comm − R) / c_obs)` is an estimate. It is not an authorization.

## 5. Target runs

| Run | Input | Kind | State |
|---|---|---|---|
| Gate A | v2.8.5 mock-1 loa-124, positions `[174:176)` = indices 174, 175 only | validation | not authorized |
| trial | v3.0.6 mock-0 matterhorn-124, positions `[174:176)` = indices 174, 175 only | CP4 trial | not authorized |
| first full run | v3.0.6 mock-0 matterhorn-124 | production | not authorized |
| later runs | mocks 1, 2, … | bounded CP5 batches | not planned until CP5 |
| null run | v3.0.6 mock-0 matterhorn-0 | optional validation | PI decision |
| Gate B | collaborator, own scratch | portability, non-blocking | not started |

## 6. Checkpoint states

| CP | Scope | State | Authorization |
|---|---|---|---|
| CP0 | read-only alignment | DONE 2026-12-03 | PI reviews 2026-12-03 |
| CP1a | preserve Gate-A reference (narrow CFS write) | DONE 2026-12-03 | PI approval 2026-12-03 |
| CP1b | draft kit in HOME worktree, static QA | DONE 2026-12-03 | PI approval 2026-12-03 |
| CP2 | Git refs + commit K + CFS install + board | in progress (see the live board) | PI approval 2026-12-03, rulings D1–D8 |
| CP3 | Gate A | not authorized | — |
| CP4 | trial + first full run | not authorized | — |
| CP5/6+ | bounded batches | not authorized | — |

## History (append-only)

| When (UTC) | Event | Evidence |
|---|---|---|
| 2026-12-03 | CP0 alignment complete (read-only reviews). Budget planning value 342.5 node-hours (Iris), per PI. | plan doc |
| 2026-12-03 | CP1a: created `F/` and `F/references/` (2750); copied pilot M `outputs/` (10 files) + `provenance/STAGED.env` from `/pscratch/sd/j/jibancat/pilot_mirror_2lpt1_891db99_20260907`; 11/11 source hashes verified at destination; reference made read-only. Not copied: staged `code/`, 2 wrapper logs (588 B). | `F/references/pilotM_mock-1_v2.8.5_20260907/{SHA256SUMS,REFERENCE.md}`; SHA256SUMS sha256 `09e1ca76…` |
| 2026-12-03 | CP1b: worktree `/global/homes/j/jibancat/worktrees/finder-2lpt-v1` detached at `891db99`; `launchkit/` drafted, uncommitted; static QA 42/42 PASS; no branch, tag, commit, push, install, PSCRATCH write or Slurm job. STOP for PI review. | `launchkit/tests/static_qa.sh` |
| 2026-12-03 | CP2 approved by the PI with rulings: D1 Git refs approved; D2 immutable kit install and control board approved; D3 no resume for now; D4 no new Gate A only for pure `*.md` / control-board text changes, any script, config, pin, manifest-logic, runtime, library or wrapper change needs requalification; D5 confirmed, trial slice `[174:176)` = indices 174 and 175 only, 85 node-hours is an authorization cap, not an expected cost; D6 the two pilot-M wrapper logs stay where they are; D7 `desi_y3` pointer deferred; D8 final QA, `deliver.sh` and board update stay manual. Kit `.md` files updated to record D4/D5 before K. | PI message 2026-12-03 |

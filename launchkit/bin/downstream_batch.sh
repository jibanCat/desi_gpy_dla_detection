#!/usr/bin/env bash
# downstream_batch.sh — post-production pipeline for a GP-DLA mock run, as a Slurm job.
#
# KIT VERSION (finder-2lpt-v1 launch kit). Changes vs the mirror's submission/downstream_batch.sh:
#   - job count and position count come from $RUN/provenance/STAGED.env (N is per mock), not 6 / 1150;
#   - MOCKDIR, TRUTH_CAT, BAL_CAT come from $RUN/provenance/RESOLVED_PATHS.txt (no hardcoded names);
#   - the run root must pass the kit write guard (S1);
#   - the software stack is the kit runtime (pinned main-2.3.1, kit libcerf), not plain `main`;
#   - no CFS delivery here: SHARE must be unset; the durable copy is bin/deliver.sh (xfer QOS);
#   - kit.2: positions without an h5 pass only if their pixel has zero quasars in the finder's
#     selection (bin/absentee_gate.py; PI ruling 3(a), 2026-12-05), not by a fixed count.
# Every science step and gate below is otherwise unchanged.
#
# WHY BATCH: production-scale downstream work is NOT login-node work. add_dla_flags.py
# on ~800k catalogue rows exceeds 2 minutes, and the four P/C cells each stream the full
# truth + zcat + catalogue. Running this on a login node violates NERSC policy and will
# be throttled or killed. This wrapper is the ONLY sanctioned way to run production
# downstream processing.
#
# EXECUTION MODEL (PI ruling):
#   - This script is COPIED out of the CFS mirror to $RUN/ and submitted from there.
#   - Every script it invokes comes from $RUN/code (the staged, writable execution tree).
#   - It NEVER executes anything from the CFS mirror, and never from the active $HOME repo.
#   - The CFS mirror and the input mock are read-only inputs only.
#
# Usage: submitted by bin/stage_and_launch.sh --submit (afterany on the finder jobs), as
#   sbatch --chdir=$RUN --dependency=afterany:<ids> --export=ALL,RUN=<run root>,RELEASE=v3.0.6,FROZEN_SHA=<sha> \
#          $RUN/downstream_batch.sh
# Do NOT run on a login node.
#
# Every stage is fail-fast. A failed gate exits non-zero and NOTHING is packaged.

#SBATCH -A desi
#SBATCH -q shared
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH -t 04:00:00
#SBATCH -J gpdla_downstream
#SBATCH -o downstream_%j.log
#SBATCH -e downstream_err_%j.log

set -euo pipefail

# ---- required inputs ----------------------------------------------------------
RUN="${RUN:?RUN must be set to the run root}"
RELEASE="${RELEASE:?RELEASE must be set, e.g. v3.0.6}"
FROZEN_SHA="${FROZEN_SHA:?FROZEN_SHA must be set to the authoritative frozen science SHA}"
KIT_ROOT="${KIT_ROOT:?KIT_ROOT must be exported by the kit}"
# shellcheck source=kit_common.sh
source "$KIT_ROOT/bin/kit_common.sh"
kit_guard run "$RUN" || { echo "[downstream] FATAL: run root refused by the kit write guard" >&2; exit 1; }
_staged () { sed -n "s/^$1=//p" "$RUN/provenance/STAGED.env"; }
_rpath ()  { sed -n "s/^$1=//p" "$RUN/provenance/RESOLVED_PATHS.txt"; }
EXPECT_POSITIONS="$(_staged EXPECT_POSITIONS)"
EXPECT_JOBS="$(_staged EXPECT_JOBS)"
MOCKDIR="$(_rpath MOCKDIR)"; TRUTH_CAT="$(_rpath TRUTH_CAT)"; BAL_CAT="$(_rpath BAL_CAT)"; QSOCAT="$(_rpath QSOCAT)"
[[ "$EXPECT_POSITIONS" =~ ^[0-9]+$ ]] && [[ "$EXPECT_JOBS" =~ ^[0-9]+$ ]] || { echo "[downstream] FATAL: STAGED.env lacks EXPECT_POSITIONS/EXPECT_JOBS" >&2; exit 1; }
[ -d "$MOCKDIR" ] && [ -r "$TRUTH_CAT" ] && [ -r "$BAL_CAT" ] && [ -r "$QSOCAT" ] || { echo "[downstream] FATAL: inputs from RESOLVED_PATHS.txt not readable" >&2; exit 1; }
[ -z "${SHARE:-}" ] || { echo "[downstream] FATAL: SHARE is set; CFS delivery is bin/deliver.sh, not this job" >&2; exit 1; }

CODE="$RUN/code"
OUT="$RUN/outputs"
BUNDLE="$RUN/combined_catalog"
PROV="$RUN/provenance"
RUN_NAME="$(basename "$RUN")"

die () { echo "[downstream] FATAL: $*" >&2; exit 1; }

echo "[downstream] ============================================================"
echo "[downstream] run        : $RUN_NAME"
echo "[downstream] code tree  : $CODE"
echo "[downstream] outputs    : $OUT"
echo "[downstream] mock       : $MOCKDIR"
echo "[downstream] release    : $RELEASE"
echo "[downstream] frozen sha : $FROZEN_SHA"
echo "[downstream] started    : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[downstream] ============================================================"

# ---- 0. execution-location assertions ------------------------------------------
case "$CODE" in
    /pscratch/*) : ;;
    *) die "code tree is not under /pscratch: $CODE" ;;
esac
[ -d "$CODE" ] || die "staged code tree missing: $CODE"
[ -d "$OUT" ]  || die "outputs dir missing: $OUT"
[ -w "$CODE" ] || die "staged code tree not writable: $CODE"
echo "[downstream] 0/16 execution-location assertions OK (running from \$PSCRATCH staged tree)"

# ---- 0b. FINDER SLURM-STATE GATE (first science-relevant gate) -------------------
# The dependency is `afterany`, so this job runs once all EXPECT_JOBS finder jobs are TERMINAL,
# regardless of outcome. It must therefore independently prove they all SUCCEEDED before
# anything downstream happens. No automatic finder retry is authorized.
echo "[downstream] 0b/16 finder Slurm-state gate"
# Job IDs come from $PROV/FINDER_JOB_IDS.txt (one per line), written by the launch step.
# A FILE, not an env var: `sbatch --export` treats commas as separators BETWEEN variable
# assignments, so a comma-joined FINDER_JOB_IDS silently arrives truncated to its first
# element. (Observed 2026-09-08: job 58055293 received 1 of 6 IDs and correctly refused.)
# An env var is still honoured as a fallback, accepting comma OR colon OR space.
_JIDFILE="$PROV/FINDER_JOB_IDS.txt"
if [ -s "$_JIDFILE" ]; then
    mapfile -t _JIDS < <(grep -oE '[0-9]+' "$_JIDFILE")
    FINDER_JOB_IDS="$(printf '%s,' "${_JIDS[@]}")"; FINDER_JOB_IDS="${FINDER_JOB_IDS%,}"
    echo "[downstream]   job IDs read from $_JIDFILE"
else
    FINDER_JOB_IDS="${FINDER_JOB_IDS:?no $_JIDFILE and FINDER_JOB_IDS unset}"
    mapfile -t _JIDS < <(echo "$FINDER_JOB_IDS" | tr ',:' '\n\n' | grep -oE '[0-9]+')
    echo "[downstream]   job IDs read from the environment (fallback)"
fi
echo "[downstream]   finder jobs: ${_JIDS[*]} (${#_JIDS[@]} total)"
[ "${#_JIDS[@]}" -eq "$EXPECT_JOBS" ] || die "expected $EXPECT_JOBS finder job IDs, got ${#_JIDS[@]}"
{
  echo "# finder Slurm-state audit $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf '%-14s %-14s %-10s %s\n' JOBID STATE EXITCODE ELAPSED
} > "$PROV/FINDER_STATE_AUDIT.txt"
_bad=0
for _j in "${_JIDS[@]}"; do
    _row=$(sacct -j "$_j" -X -n -P --format=State,ExitCode,Elapsed 2>/dev/null | head -1)
    _st=${_row%%|*}; _rest=${_row#*|}; _ec=${_rest%%|*}; _el=${_rest#*|}
    printf '%-14s %-14s %-10s %s\n' "$_j" "${_st:-NOTFOUND}" "${_ec:-NA}" "${_el:-NA}" \
        >> "$PROV/FINDER_STATE_AUDIT.txt"
    if [ "$_st" != "COMPLETED" ] || [ "$_ec" != "0:0" ]; then
        echo "[downstream]   BAD: job $_j state=${_st:-NOTFOUND} exit=${_ec:-NA}"
        _bad=$((_bad+1))
    fi
done
cat "$PROV/FINDER_STATE_AUDIT.txt"
if [ "$_bad" -ne 0 ]; then
    die "$_bad of $EXPECT_JOBS finder jobs did not finish COMPLETED/0:0 — audit written to $PROV/FINDER_STATE_AUDIT.txt. Returning to PI; no combine, no P/C, no packaging, no delivery."
fi
echo "[downstream]   all $EXPECT_JOBS finder jobs COMPLETED 0:0"

# kit runtime: pinned main-2.3.1, kit libcerf, home paths stripped; writes a runtime record
export KIT_CODE_ROOT="$CODE"; OUTDIR="$OUT"
source "$KIT_ROOT/bin/runtime_env.sh"
cd "$CODE"

# ---- 1. H5 / process-layer completeness ----------------------------------------
echo "[downstream] 1/15 h5/process-layer completeness"
python slurm/nersc/production/resume_positions.py \
    --mockdir "$MOCKDIR" --procdir "$OUT/figures/processed" --summary \
    > "$PROV/not_done_positions.txt" 2> "$PROV/resume_summary.txt" || die "resume_positions.py failed"
cat "$PROV/resume_summary.txt"
N_NOT_DONE=$(wc -l < "$PROV/not_done_positions.txt")
# kit.2 (PI ruling 3(a), 2026-12-05): no fixed limit. Every position without an h5 is allowed only
# if its pixel has zero quasars in the finder's own selection (bin/absentee_gate.py); any other
# absent position stops the job.
python "$KIT_ROOT/bin/absentee_gate.py" --code "$CODE" --mockdir "$MOCKDIR" --qsocat "$QSOCAT" \
    --not-done "$PROV/not_done_positions.txt" > "$PROV/ABSENTEE_GATE.txt" \
    || { cat "$PROV/ABSENTEE_GATE.txt"; die "absentee gate FAILED: a position without an h5 has quasars in the finder's selection (or the check could not run). Investigate before packaging."; }
cat "$PROV/ABSENTEE_GATE.txt"
N_ABSENT_EXPLAINED=$(grep -c '^ABSENTEE .*-> explained$' "$PROV/ABSENTEE_GATE.txt" || true)
[ "$N_ABSENT_EXPLAINED" -eq "$N_NOT_DONE" ] || die "absentee gate accounted for $N_ABSENT_EXPLAINED of $N_NOT_DONE absent positions"
echo "[downstream]   $N_NOT_DONE position(s) without an h5, all with zero quasars in the finder's selection"
grep -q "present-but-bad=0" "$PROV/resume_summary.txt" || die "resume_positions reported present-but-bad h5 files"

# ---- 2. catalogue-position completeness gate (authoritative) --------------------
echo "[downstream] 2/15 catalogue-position completeness gate"
python examples/combine_dlacat.py --procdir "$OUT" \
    --out "$OUT/combined_dlacat.fits" \
    --expect-positions "$EXPECT_POSITIONS" --fail-on-gap \
    || die "catalogue-position gate FAILED — incomplete production, refusing to package"
echo "[downstream]   gate PASSED: all $EXPECT_POSITIONS positions covered"

# ---- 3. finder-log audit -------------------------------------------------------
echo "[downstream] 3/15 finder-log audit"
if grep -rlq -e "Could not load the compiled C Voigt extension" "$OUT/logs/" 2>/dev/null; then
    grep -rl -e "Could not load the compiled C Voigt extension" "$OUT/logs/" | head
    die "COMPILED VOIGT FALLBACK DETECTED — production release FAILS, do not deliver"
fi
echo "[downstream]   compiled Voigt CONFIRMED (no fallback warning in any log)"
if grep -rniq -e "traceback" -e "memoryerror" -e "oom-kill" -e "segmentation fault" "$OUT/logs/" 2>/dev/null; then
    grep -rniE -e "traceback|memoryerror|oom-kill|segmentation fault" "$OUT/logs/" | head -20
    die "hard error signature found in finder logs"
fi
echo "[downstream]   no traceback / OOM / segfault signatures"
echo "[downstream]   NOTE: 'All-NaN slice encountered' and 'Mean of empty slice' are ACCEPTED"
echo "[downstream]         (min_z_separation rejection; 114/192 historical task logs)."
N_NANWARN=$(grep -rl -e "All-NaN slice encountered" "$OUT/logs/" 2>/dev/null | wc -l)
echo "[downstream]         observed in $N_NANWARN log files this run"

# ---- 4. processed-symlink SCIENCE gate -----------------------------------------
# molly's --restrict-truth-to-processed looks for <catalog-dir>/processed. Without it
# the truth denominator silently becomes the full survey, which is a DIFFERENT science
# result. This is a provenance gate, not a convenience symlink.
echo "[downstream] 4/15 processed-symlink science gate"
ln -sfn figures/processed "$OUT/processed"
[ -L "$OUT/processed" ] || die "processed is not a symlink"
[ "$(readlink "$OUT/processed")" = "figures/processed" ] || \
    die "processed symlink points at $(readlink "$OUT/processed"), expected figures/processed"
[ -d "$OUT/processed" ] || die "processed symlink does not resolve to a directory"
N_H5=$(find "$OUT/processed/" -maxdepth 1 -name 'processed-spectra-16-*.h5' | wc -l)
[ "$N_H5" -ge 2 ] || die "processed set has only $N_H5 h5 files — truth scope would be wrong"
echo "[downstream]   TRUTH_SCOPE = processed sightlines ($N_H5 h5 files)"
echo "TRUTH_SCOPE=processed_sightlines" >> "$PROV/STAGED.env"
echo "N_PROCESSED_H5=$N_H5"           >> "$PROV/STAGED.env"

# ---- 5-7. combine + flags + clipping + header stamp (historical wrapper) --------
# package_catalog.sh does: combine -> add_dla_flags -> np.clip + header stamp ->
# copy BASELINE.env -> _write_catalog_readme.py
# It resolves $REPO via `git rev-parse --show-toplevel`, which fails on a git-archive
# tree, so the disposable staged copy gets a throwaway git repo. See §git-init shim.
echo "[downstream] 5/15 packaging git-init shim (disposable staged copy ONLY)"
if [ ! -d "$CODE/.git" ]; then
    git init -q "$CODE" || die "git init shim failed"
    echo "[downstream]   git init applied to $CODE (NOT a provenance record — see notes)"
else
    echo "[downstream]   .git already present in staged tree"
fi
[ "$(git -C "$CODE/slurm/nersc/production" rev-parse --show-toplevel)" = "$CODE" ] \
    || die "git shim did not make \$REPO resolve to the staged tree"

echo "[downstream] 6/15 combine + flags + clipping + provenance stamp"
bash slurm/nersc/production/package_catalog.sh \
    --rundir "$RUN" --release "$RELEASE" \
    --bal-cat "$BAL_CAT" \
    --expect-positions "$EXPECT_POSITIONS" \
    --lyb-veto-dz 0.005 \
    --source-label "$RUN_NAME" \
    --code-commit "$FROZEN_SHA" \
    --out "$BUNDLE" \
    || die "package_catalog.sh failed"

# ---- 8-9. truth / P-C analysis, four diagnostic cells --------------------------
echo "[downstream] 7/15 truth / P-C analysis (4 cells)"
for NHI in 20.0 20.3; do
    echo "[downstream]   cell nhi$NHI"
    python examples/molly_faithful_pc_plots.py \
        --catalog-dir "$OUT" \
        --truth "$TRUTH_CAT" \
        --bal-cat "$BAL_CAT" --no-bal \
        --mockdir "$MOCKDIR" \
        --snr-min 2.0 --nhi-min "$NHI" --truth-nhi-min "$NHI" \
        --gp-conf 0.99 --lyb-veto --restrict-truth-to-processed \
        --out "$BUNDLE/diagnostics/nhi$NHI" \
        || die "P/C analysis failed for nhi$NHI"
    # leaving --lam-rf-min unset produces BOTH lya_only and lya_lyb
done

echo "[downstream] 8/15 diagnostics tree audit"
for d in nhi20.0 nhi20.3; do
    for w in lya_only lya_lyb; do
        for f in molly_summary.tsv molly_matrix.tsv molly_pc_vs_pdla.png \
                 molly_pc_vs_snr.png molly_purity_matrix.png molly_completeness_matrix.png; do
            [ -s "$BUNDLE/diagnostics/$d/$w/$f" ] || die "missing/empty diagnostics/$d/$w/$f"
        done
    done
    [ -s "$BUNDLE/diagnostics/$d/molly_summary_combined.tsv" ] || die "missing diagnostics/$d/molly_summary_combined.tsv"
done
echo "[downstream]   32/32 diagnostics paths present"

# ---- 10. shipped-README provenance supplement ----------------------------------
echo "[downstream] 9/15 append provenance note to shipped README"
NOTE="$RUN/README_PROVENANCE_NOTE.md"
[ -f "$NOTE" ] || die "provenance note not staged at $NOTE"
grep -q "Provenance note — reading" "$BUNDLE/README.md" || cat "$NOTE" >> "$BUNDLE/README.md"

# ---- 11-13. FITS schema + CODECMT release assertion ----------------------------
echo "[downstream] 10/15 FITS schema + CODECMT release assertion"
python - "$BUNDLE/dlacat-${RELEASE}-mockcat.fits" "$FROZEN_SHA" <<'PY' || die "FITS contract assertion FAILED"
import sys, fitsio, numpy as np
F, FROZEN = sys.argv[1], sys.argv[2]
EXP = ['TARGETID','RA','DEC','Z_QSO','SNR_FOREST','SNR_REDSIDE','DLAID','Z_DLA','Z_DLA_ERR',
       'NHI','NHI_ERR','DLAFLAG','P_DLA','P_NULL','LOGP_DLA','LOGP_NULL','MODEL_P',
       'LYBETA_FLAG','LYBETA_PARENT_TID','LYBETA_PARENT_Z','BAL_FLAG',
       'NHI_CONSISTENCY_FLAG','PDLA_SATURATED_FLAG']
ok = True
def chk(c, l, d=""):
    global ok
    print(("  PASS  " if c else "  FAIL  ") + l + (("   " + d) if d else "")); ok = ok and bool(c)
f = fitsio.FITS(F); h = f[1]; k = h.read_header(); c = h.get_colnames()
chk(len(f) == 2, "2 HDUs")
chk(h.get_extname() == 'DLACAT', "EXTNAME==DLACAT", h.get_extname())
chk(c == EXP, "23 columns in exact contract order", "n=%d" % len(c))
chk(str(k.get('CODECMT','')).strip() == FROZEN, "CODECMT == frozen science SHA", str(k.get('CODECMT')))
for key in ['SRCRUN','COMBTOOL','FLAGTOOL','LYBDZ','PDLACLIP','NROWS','NUNQTID','PKGDATE']:
    chk(key in k, "header %s present" % key, str(k.get(key))[:40])
chk(str(k.get('PDLACLIP','')).strip().upper() in ('T','TRUE'), "PDLACLIP set")
d = fitsio.read(F, ext=1)
chk(bool(np.all(d['P_DLA'] >= 0) and np.all(d['P_DLA'] <= 1)), "P_DLA in [0,1]")
chk(bool(np.all(d['P_NULL'] >= 0) and np.all(d['P_NULL'] <= 1)), "P_NULL in [0,1]")
chk(bool(np.allclose(d['P_DLA'] + d['P_NULL'], 1.0, atol=1e-9)), "P_DLA+P_NULL==1")
for col in ['Z_DLA','NHI','P_DLA','P_NULL','Z_QSO']:
    chk(bool(np.all(np.isfinite(d[col]))), "%s all finite" % col)
chk(bool(np.all(d['Z_QSO'] > 2.0) and np.all(d['Z_QSO'] < 4.25)), "Z_QSO obeys frozen 2.0<z<4.25")
chk(bool(np.all(d['Z_DLA'] < d['Z_QSO'])), "every absorber foreground to its QSO")
print("  rows=%d uniqueTID=%d" % (len(d), len(np.unique(d['TARGETID']))))
sys.exit(0 if ok else 1)
PY
echo "[downstream]   FITS contract + CODECMT gate PASSED"

# ---- 14. checksums -------------------------------------------------------------
echo "[downstream] 11/15 generate SHA256SUMS"
cd "$BUNDLE"
find . -type f ! -name SHA256SUMS -printf '%P\n' | LC_ALL=C sort > "$PROV/.bundle_list"
xargs -d '\n' sha256sum < "$PROV/.bundle_list" > SHA256SUMS
rm -f "$PROV/.bundle_list"
echo "[downstream]   $(wc -l < SHA256SUMS) entries"

echo "[downstream] 12/15 verify SHA256SUMS (as the collaborator would)"
sha256sum -c --quiet SHA256SUMS || die "bundle checksum verification FAILED"

# ---- 15. output-contract audit --------------------------------------------------
echo "[downstream] 13/15 output-contract audit"
for f in "dlacat-${RELEASE}-mockcat.fits" README.md BASELINE.env SHA256SUMS; do
    [ -s "$BUNDLE/$f" ] || die "bundle missing $f"
done
[ -d "$BUNDLE/diagnostics" ] || die "bundle missing diagnostics/"
echo "[downstream]   bundle contract OK"

echo "[downstream] 14/15 record downstream provenance"
{
  echo "# downstream completed $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "DOWNSTREAM_SLURM_JOB_ID=${SLURM_JOB_ID:-NA}"
  echo "RELEASE=$RELEASE"
  echo "EXPECT_POSITIONS=$EXPECT_POSITIONS"
  echo "N_NOT_DONE_POSITIONS=$N_NOT_DONE"
  echo "ABSENTEE_GATE=$(grep -o '^ABSENTEE_GATE [A-Z]*' "$PROV/ABSENTEE_GATE.txt" | awk '{print $2}') (explained=$N_ABSENT_EXPLAINED; rule: zero quasars in the finder selection, no count limit)"
  echo "DOWNSTREAM_KIT_ROOT=$KIT_ROOT"
  echo "DOWNSTREAM_KIT_COMMIT=${KIT_COMMIT:-unknown}"
  echo "N_PROCESSED_H5=$N_H5"
  echo "N_NANWARN_LOGS=$N_NANWARN"
  echo "COMPILED_VOIGT=CONFIRMED"
  echo "CODECMT_ASSERTED=$FROZEN_SHA"
  echo "BUNDLE=$BUNDLE"
  echo "BUNDLE_SHA256SUMS=$(sha256sum "$BUNDLE/SHA256SUMS" | awk '{print $1}')"
  echo "FINAL_CATALOG_SHA256=$(sha256sum "$BUNDLE/dlacat-${RELEASE}-mockcat.fits" | awk '{print $1}')"
} > "$PROV/DOWNSTREAM.env"
cat "$PROV/DOWNSTREAM.env"

# ---- 16. no CFS delivery in this job ------------------------------------------------
# The durable copy (bundle + processed h5 + provenance) is bin/deliver.sh on the xfer QOS,
# run after the coordinator's QA. This job wrote only under $RUN on $PSCRATCH.
echo "[downstream] 16/16 bundle stays on \$PSCRATCH; durable copy = bin/deliver.sh (after QA)"
echo "[downstream] DONE. bundle: $BUNDLE"
echo "[downstream] finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"

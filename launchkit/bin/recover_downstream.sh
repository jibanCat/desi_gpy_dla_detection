#!/usr/bin/env bash
# launchkit/bin/recover_downstream.sh — downstream-only recovery of one full campaign run (kit.2).
#
# PI ruling 2(a) + D3 amendment (CP5, 2026-12-05): "no resume" stands, except that the downstream
# job alone may be rerun on an existing run root, and only when ALL of these hold:
#   (1) every finder job of the run completed 0:0 (no finder job is ever rerun here);
#   (2) the existing finder outputs and provenance verify;
#   (3) the failed downstream attempt is preserved unchanged.
# Anything else is refused: STOP and report to the PI.
#
#   bash <kit>/bin/recover_downstream.sh --run <run root>                                   # dry-run (default)
#   bash <kit>/bin/recover_downstream.sh --run <run root> --submit --authorized-node-hours X
#
# Dry-run: every read-only check and the plan; writes nothing, submits nothing.
# --submit (installed kit only): preserve the failed attempt, stage this kit's downstream as
#   <run root>/downstream_batch.recovery.sh, submit it (no dependency: the finder jobs are done),
#   record provenance/RECOVERY.env. One recovery per run: a failed recovery is a STOP.
# The failed attempt: its three generic-name records (FINDER_STATE_AUDIT.txt, not_done_positions.txt,
# resume_summary.txt), which a new downstream would overwrite, are moved (rename: bytes and
# timestamps unchanged) into provenance/failed_downstream_<job>/; its job-named files (Slurm logs,
# runtime record) and the downstream script that ran stay where they are. ATTEMPT.sha256 hashes all
# of them, taken before the move and verified after it; the folder is made read-only.
set -euo pipefail
KIT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
# shellcheck source=kit_common.sh
source "$KIT_ROOT/bin/kit_common.sh"

ACTION=dry-run; RUN=""; AUTH_NH=""
while [ $# -gt 0 ]; do
    case "$1" in
        --run) RUN="$2"; shift 2 ;;
        --dry-run) ACTION=dry-run; shift ;;
        --submit) ACTION=submit; shift ;;
        --authorized-node-hours) AUTH_NH="$2"; shift 2 ;;
        *) kit_die "unknown argument: $1" ;;
    esac
done
[ -n "$RUN" ] || kit_die "--run <run root> is required"
refuse () { kit_die "RECOVERY REFUSED: $*"; }

# --- 0. kit identity and submitter environment ----------------------------------------------
kit_identity
[ "$ACTION" = dry-run ] || [ "$KIT_MODE" = installed ] \
    || kit_die "--$ACTION needs an installed, read-only kit under $CAMPAIGN_CFS_ROOT/launchkits/ (this is $KIT_MODE)"
kit_check_submit_env
kit_log "recovery kit $KIT_MODE commit=$KIT_COMMIT install=$KIT_INSTALL_SHA256"

# --- 1. run root -------------------------------------------------------------------------------
case "$RUN" in /*) ;; *) refuse "--run must be an absolute path" ;; esac
RUN="$(kit_canon "$RUN")"
kit_guard run "$RUN" || refuse "run root refused by the write guard"
[ -d "$RUN" ] || refuse "run root does not exist: $RUN"
NAME="$(basename "$RUN")"
[[ "$NAME" =~ ^${RUN_PREFIX}v3\.0\.6_mock-[0-9]+_matterhorn-[0-9]+_[0-9]{8}$ ]] \
    || refuse "not a full campaign run (Gate-A and trial runs have no downstream): $NAME"
PROV="$RUN/provenance"; CODE="$RUN/code"; OUT="$RUN/outputs"
for f in STAGED.env LAUNCH.env FINDER_JOB_IDS.txt DOWNSTREAM_JOB_ID.txt INPUT_MANIFEST.txt RESOLVED_SETTINGS.txt RESOLVED_PATHS.txt "$NAME.env"; do
    [ -s "$PROV/$f" ] || refuse "missing provenance record $f"
done
st ()  { sed -n "s/^$1=//p" "$PROV/STAGED.env" | head -1; }
la ()  { sed -n "s/^$1=//p" "$PROV/LAUNCH.env" | head -1; }
rp ()  { sed -n "s/^$1=//p" "$PROV/RESOLVED_PATHS.txt" | head -1; }
sacct_row () { sacct -j "$1" -X -n -P --format=State,ExitCode,Elapsed 2>/dev/null | head -1; }

# --- 2. condition (1): every finder job completed 0:0 -------------------------------------------
mapfile -t JIDS < <(grep -oE '[0-9]+' "$PROV/FINDER_JOB_IDS.txt")
NJOBS="$(st EXPECT_JOBS)"
[ "${#JIDS[@]}" = "$NJOBS" ] || refuse "FINDER_JOB_IDS.txt has ${#JIDS[@]} ids for EXPECT_JOBS=$NJOBS"
[ "$(la FINDER_JOB_IDS)" = "${JIDS[*]}" ] || refuse "LAUNCH.env FINDER_JOB_IDS differ from FINDER_JOB_IDS.txt"
for j in "${JIDS[@]}"; do
    row="$(sacct_row "$j")"
    [ "${row%%|*}" = COMPLETED ] && [ "$(cut -d'|' -f2 <<< "$row")" = "0:0" ] \
        || refuse "finder job $j is ${row:-NOT FOUND} (condition 1: every finder job COMPLETED 0:0)"
done
kit_log "condition 1: all $NJOBS finder jobs COMPLETED 0:0 (${JIDS[*]})"

# --- 3. the failed downstream attempt: terminal, failed, stopped before packaging --------------
DSJ="$(tr -d '[:space:]' < "$PROV/DOWNSTREAM_JOB_ID.txt")"
[[ "$DSJ" =~ ^[0-9]+$ ]] && [ "$(la DOWNSTREAM_JOB_ID)" = "$DSJ" ] || refuse "downstream job id records disagree"
DROW="$(sacct_row "$DSJ")"; DST="${DROW%%|*}"; DEC="$(cut -d'|' -f2 <<< "$DROW")"
case "$DST" in
    COMPLETED) [ "$DEC" != "0:0" ] || refuse "downstream $DSJ COMPLETED 0:0 — nothing to recover" ;;
    FAILED|CANCELLED*|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|BOOT_FAIL|DEADLINE|PREEMPTED) ;;
    *) refuse "downstream $DSJ is ${DROW:-NOT FOUND}; it must be terminal" ;;
esac
DLOG="$RUN/downstream_${DSJ}.log"; DERR="$RUN/downstream_err_${DSJ}.log"
[ -s "$DLOG" ] && [ -f "$DERR" ] || refuse "failed attempt's Slurm logs missing ($DLOG, $DERR)"
[ ! -e "$PROV/DOWNSTREAM.env" ] || refuse "DOWNSTREAM.env exists: a downstream already finished"
[ ! -e "$RUN/combined_catalog" ] || refuse "combined_catalog/ exists: the failed attempt reached packaging"
! grep -q '^TRUTH_SCOPE=' "$PROV/STAGED.env" || refuse "STAGED.env was appended by a downstream (it passed step 4)"
[ ! -e "$CODE/.git" ] || refuse "staged tree has the packaging git shim (the failed attempt passed step 5)"
[ ! -e "$PROV/RECOVERY.env" ] && ! compgen -G "$PROV/failed_downstream_*" >/dev/null \
    || refuse "a recovery was already made for this run (one per run; a failed recovery is a STOP)"
[ ! -e "$RUN/downstream_batch.recovery.sh" ] || refuse "downstream_batch.recovery.sh already exists"
FATAL_LINE="$(grep -m1 'FATAL' "$DERR" || true)"
kit_log "failed attempt: downstream $DSJ $DST $DEC; stopped before packaging; error: ${FATAL_LINE:-none recorded}"

# --- 4. condition (2a): provenance verifies -----------------------------------------------------
[ "$(st SCIENCE_CODE_SHA)" = "$SCIENCE_SHA" ] || refuse "STAGED science SHA is not $SCIENCE_SHA"
[ "$(kit_sha "$PROV/$NAME.env")" = "$(st CONFIG_SHA256)" ] || refuse "run config differs from its STAGED hash"
[ "$(kit_sha "$PROV/INPUT_MANIFEST.txt")" = "$(st INPUT_MANIFEST_SHA256)" ] || refuse "INPUT_MANIFEST.txt differs from its STAGED hash"
[ "$(kit_sha "$PROV/RESOLVED_SETTINGS.txt")" = "$(st RESOLVED_SCIENCE_SHA256)" ] || refuse "RESOLVED_SETTINGS.txt differs from its STAGED hash"
[ "$(kit_sha "$CODE/slurm/nersc/production/submit_desi_mock_nersc.sh")" = "$(st WRAPPER_SHA256)" ] || refuse "staged wrapper differs from STAGED"
[ "$(kit_sha "$CODE/slurm/nersc/production/launch_nersc.sh")" = "$(st LAUNCHER_SHA256)" ] || refuse "staged launcher differs from STAGED"
# staged tree after staging = 891db99 blob by blob, except the one path stage_and_launch.sh replaces
# after its own tree check: the hardened wrapper, which must be the pinned blob
WRAP=slurm/nersc/production/submit_desi_mock_nersc.sh
BLOBS="$(grep -v '^#' "$MIRROR/provenance/SOURCE_GIT_BLOBS.txt" | grep .)"
NBAD="$(paste <(printf '%s\n' "$BLOBS" | cut -c1-40) <(printf '%s\n' "$BLOBS" | cut -c43-) \
              <(printf '%s\n' "$BLOBS" | cut -c43- | sed "s|^|$CODE/|" | git hash-object --no-filters --stdin-paths) \
        | awk -F'\t' -v w="$WRAP" '$1 != $3 && $2 != w' | wc -l)"
[ "$NBAD" -eq 0 ] || refuse "staged tree differs from $SCIENCE_SHA in $NBAD blob(s) besides the wrapper"
[ "$(git hash-object --no-filters "$CODE/$WRAP")" = "$WRAPPER_GIT_BLOB" ] || refuse "staged wrapper is not blob $WRAPPER_GIT_BLOB"
[ "$(kit_sha "$CODE/gpy_dla_detection/_voigt.so")" = "$VOIGT_SO_SHA256" ] || refuse "staged _voigt.so differs from pin"
kit_log "staged tree = $SCIENCE_SHA ($(grep -c . <<< "$BLOBS") blobs; $WRAP = pinned hardened wrapper $WRAPPER_GIT_BLOB) + pinned _voigt.so"
SKIT="$(st KIT_ROOT)"
[ -s "$SKIT/INSTALL_MANIFEST.sha256" ] && [ "$(kit_sha "$SKIT/INSTALL_MANIFEST.sha256")" = "$(st KIT_INSTALL_SHA256)" ] \
    && ( cd "$SKIT" && sha256sum -c --quiet INSTALL_MANIFEST.sha256 ) || refuse "the kit that staged the run ($SKIT) no longer verifies"
[ "$(kit_sha "$RUN/downstream_batch.sh")" = "$(kit_sha "$SKIT/bin/downstream_batch.sh")" ] \
    || refuse "the run's downstream_batch.sh is not the staging kit's copy"
kit_log "condition 2 (provenance): STAGED hashes, staged tree = $SCIENCE_SHA, staging kit $(st KIT_COMMIT | cut -c1-12) verified"
# input freeze: regenerate the manifest with this kit's generator and compare the freeze fields
mf () { sed -n "s/^$1=//p" "$PROV/INPUT_MANIFEST.txt" | head -1; }
NOW="$(python3 "$KIT_ROOT/bin/make_mock_config.py" --kit-root "$KIT_ROOT" --run-root "$RUN" --mock "$(mf MOCK)" \
        --variant "$(mf VARIANT)" --qsocat-name "$(mf QSOCAT | awk '{print $1}')" --truth-name "$(mf TRUTH_CAT | awk '{print $1}')" \
        --bal-name "$(mf BAL_CAT | awk '{print $1}')" --hash-catalogs --out-config /dev/null --out-manifest -)" \
    || refuse "could not regenerate the input manifest"
for k in MOCKDIR VARIANT MOCK N_POSITIONS HEALPIX_FIRST HEALPIX_LAST HEALPIX_LIST_SHA256 SPECTRA_STAT_FINGERPRINT QSOCAT TRUTH_CAT BAL_CAT; do
    [ "$(sed -n "s/^$k=//p" <<< "$NOW" | head -1)" = "$(mf "$k")" ] || refuse "input freeze: $k changed since staging"
done
kit_log "condition 2 (inputs): freeze fields equal the staged INPUT_MANIFEST (healpix list, spectra fingerprint, catalog sha256)"

# --- 5. condition (2b): finder outputs verify ---------------------------------------------------
desi_py () { bash -c 'set +u; source "$0" "$1" >/dev/null 2>&1; shift; PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 python "$@"' \
                  "$DESI_ENV_SCRIPT" "$DESI_ENV_VERSION" "$@"; }
MOCKDIR="$(rp MOCKDIR)"; QSOCAT="$(rp QSOCAT)"
[ "$MOCKDIR" = "$(mf MOCKDIR)" ] || refuse "RESOLVED_PATHS MOCKDIR differs from the manifest"
ND="$(desi_py -I "$CODE/slurm/nersc/production/resume_positions.py" --mockdir "$MOCKDIR" --procdir "$OUT/figures/processed" --summary 2>&1 >/dev/null)" \
    || refuse "resume_positions.py failed"
NDLIST="$(desi_py -I "$CODE/slurm/nersc/production/resume_positions.py" --mockdir "$MOCKDIR" --procdir "$OUT/figures/processed" 2>/dev/null)"
grep -q 'present-but-bad=0' <<< "$ND" || refuse "processed h5 set has present-but-bad files: $ND"
GATE="$(desi_py -I "$KIT_ROOT/bin/absentee_gate.py" --code "$CODE" --mockdir "$MOCKDIR" --qsocat "$QSOCAT" --not-done <(printf '%s\n' "$NDLIST"))" \
    || { printf '%s\n' "$GATE" >&2; refuse "absentee gate fails on the existing outputs (condition 2)"; }
NSLICE="$(find "$OUT" -maxdepth 1 -name 'dlacat-*-mockcat-*-*.fits' | wc -l)"
[ "$NSLICE" -gt 0 ] || refuse "no slice catalogs in $OUT"
FPLIST="$( cd "$RUN" && find outputs/figures/processed -maxdepth 1 -type f -name 'processed-spectra-16-*.h5' -printf '%p %s %T@\n'
           find outputs -maxdepth 1 -type f -name 'dlacat-*-mockcat-*-*.fits' -printf '%p %s %T@\n'
           find outputs/logs -maxdepth 1 -type f -printf '%p %s %T@\n' )"
FPLIST="$(LC_ALL=C sort <<< "$FPLIST")"
FP="$(sha256sum <<< "$FPLIST" | awk '{print $1}')"
kit_log "condition 2 (outputs): $ND"
printf '%s\n' "$GATE" | sed 's/^/[kit]   /'
kit_log "condition 2 (outputs): $NSLICE slice catalogs; $(grep -c . <<< "$FPLIST") output files fingerprinted (size+mtime) = $FP"

# --- 6. plan -----------------------------------------------------------------------------------
CAP=1.00   # one downstream job: shared QOS, 32 of 128 cores (0.25 node) x 4 h
RELEASE="$(rp RELEASE)"
ATT="$PROV/failed_downstream_${DSJ}"
mapfile -t INPLACE < <(cd "$RUN" && { printf '%s\n' "downstream_${DSJ}.log" "downstream_err_${DSJ}.log" downstream_batch.sh
                                       find outputs/logs -maxdepth 1 -type f -name "runtime_env_${DSJ}_*.txt" -printf '%p\n'; })
MOVED=()
for f in FINDER_STATE_AUDIT.txt not_done_positions.txt resume_summary.txt; do [ -e "$PROV/$f" ] && MOVED+=("$f"); done
cat <<EOF
[kit] ---------------------------------------------------------------- recovery plan
[kit] run          : $NAME
[kit] failed       : downstream $DSJ ($DST $DEC)
[kit] preserve     : move ${MOVED[*]:-nothing} -> provenance/failed_downstream_${DSJ}/ ; keep in place ${INPLACE[*]}
[kit] stage        : $RUN/downstream_batch.recovery.sh  (= $KIT_ROOT/bin/downstream_batch.sh)
[kit] slurm        : -A desi -q shared -C cpu -c 32 -t 04:00:00, no dependency (finder jobs done)
[kit] cost cap     : $CAP node-hours (not an estimate, not an authorization)
[kit] action       : $ACTION
[kit] ------------------------------------------------------------------------
EOF
[ "$ACTION" = dry-run ] && { kit_log "dry-run: nothing written, nothing submitted"; exit 0; }

# --- 7. submit-only: authorization, then condition (3), then stage and submit -------------------
[[ "$AUTH_NH" =~ ^[0-9]+([.][0-9]+)?$ ]] || kit_die "--submit needs --authorized-node-hours <figure from the PI's authorization>"
awk -v c="$CAP" -v a="$AUTH_NH" 'BEGIN{exit !(c <= a)}' || kit_die "cost cap $CAP exceeds the authorized $AUTH_NH node-hours"
kit_guard run "$ATT" && kit_guard_fresh "$ATT" || refuse "attempt folder refused or exists: $ATT"
BEFORE="$( (cd "$PROV" && for f in "${MOVED[@]}"; do sha256sum "$f"; done)
           (cd "$RUN"  && for f in "${INPLACE[@]}"; do sha256sum "$f"; done) )"
( umask 0027; mkdir "$ATT" )
for f in "${MOVED[@]}"; do mv -n -- "$PROV/$f" "$ATT/$f"; [ ! -e "$PROV/$f" ] || refuse "could not move $f"; done
{
    (cd "$ATT" && for f in "${MOVED[@]}"; do sha256sum "$f"; done)
    (cd "$RUN" && for f in "${INPLACE[@]}"; do sha256sum "$f" | sed 's|  |  ../../|'; done)
} > "$ATT/ATTEMPT.sha256"
AFTER="$( (cd "$ATT" && for f in "${MOVED[@]}"; do sha256sum "$f"; done)
          (cd "$RUN" && for f in "${INPLACE[@]}"; do sha256sum "$f"; done) )"
[ "$BEFORE" = "$AFTER" ] || refuse "failed-attempt files changed while being preserved"
( cd "$ATT" && sha256sum -c --quiet ATTEMPT.sha256 ) || refuse "ATTEMPT.sha256 does not verify"
{
    echo "# failed downstream attempt preserved $(date -u +%Y-%m-%dT%H:%M:%SZ) by $(id -un) (D3 amendment, CP5)"
    echo "FAILED_DOWNSTREAM_JOB_ID=$DSJ"
    echo "FAILED_STATE=$DST"
    echo "FAILED_EXIT=$DEC"
    echo "FAILED_ELAPSED=$(cut -d'|' -f3 <<< "$DROW")"
    echo "FAILED_ERROR=${FATAL_LINE:-none recorded}"
    echo "FAILED_RUN_BY_KIT_COMMIT=$(st KIT_COMMIT)"
    echo "MOVED_HERE=${MOVED[*]:-none}"
    echo "KEPT_IN_PLACE=${INPLACE[*]}"
} > "$ATT/ATTEMPT.env"
chmod a-w "$ATT"/* && chmod a-w "$ATT"
kit_log "condition 3: failed attempt preserved in $ATT (ATTEMPT.sha256 verifies; read-only)"

install -m 555 "$KIT_ROOT/bin/downstream_batch.sh" "$RUN/downstream_batch.recovery.sh"
printf '%s\n' "$FPLIST" > "$PROV/RECOVERY_OUTPUTS_BEFORE.txt"
export KIT_ROOT
NEWJ="$(sbatch --parsable --chdir="$RUN" --export="ALL,RUN=$RUN,RELEASE=$RELEASE,FROZEN_SHA=$SCIENCE_SHA" "$RUN/downstream_batch.recovery.sh")"
[[ "$NEWJ" =~ ^[0-9]+$ ]] || refuse "sbatch did not return a job id: $NEWJ"
{
    echo "# downstream-only recovery submitted $(date -u +%Y-%m-%dT%H:%M:%SZ) by $(id -un) on $(hostname -s)"
    echo "RECOVERY_RULE=D3 amendment (CP5, 2026-12-05): finder 0:0 + outputs/provenance verify + failed attempt preserved"
    echo "RECOVERY_KIT_ROOT=$KIT_ROOT"
    echo "RECOVERY_KIT_COMMIT=$KIT_COMMIT"
    echo "RECOVERY_KIT_INSTALL_SHA256=$KIT_INSTALL_SHA256"
    echo "STAGING_KIT_COMMIT=$(st KIT_COMMIT)"
    echo "FINDER_JOB_IDS=${JIDS[*]}"
    echo "FAILED_DOWNSTREAM_JOB_ID=$DSJ"
    echo "FAILED_ATTEMPT_DIR=$ATT"
    echo "FAILED_ATTEMPT_SUMS_SHA256=$(kit_sha "$ATT/ATTEMPT.sha256")"
    echo "OUTPUTS_BEFORE_FILES=$(grep -c . <<< "$FPLIST")"
    echo "OUTPUTS_BEFORE_FINGERPRINT=$FP"
    echo "ABSENTEE_GATE_PRECHECK=$(grep -o '^ABSENTEE_GATE [A-Z]*' <<< "$GATE" | awk '{print $2}')"
    echo "RECOVERY_SCRIPT_SHA256=$(kit_sha "$RUN/downstream_batch.recovery.sh")"
    echo "RECOVERY_DOWNSTREAM_JOB_ID=$NEWJ"
    echo "COST_CAP_NODE_HOURS=$CAP"
    echo "AUTHORIZED_NODE_HOURS=$AUTH_NH"
} > "$PROV/RECOVERY.env"
kit_log "submitted recovery downstream $NEWJ for $NAME (cap $CAP). Update the control board now."

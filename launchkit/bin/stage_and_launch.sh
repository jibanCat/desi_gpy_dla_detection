#!/usr/bin/env bash
# launchkit/bin/stage_and_launch.sh — the only sanctioned way to stage and submit a
# finder-2lpt-v1 run. It never edits the mirror, the inputs or the kit.
#
# Run kind (exactly one):
#   --gate-a --date YYYYMMDD
#       historical v2.8.5/mock-1 input, positions [174,176), N2xW8, debug QOS, 00:30:00
#   --campaign --mock N --variant matterhorn-124 --qsocat-name F --truth-name F --date YYYYMMDD
#              [--trial START:END] [--walltime HH:MM:SS]
#       one v3.0.6 mock; --trial = at most 4 positions, debug QOS, 00:30:00, no downstream
# Action (default --dry-run):
#   --dry-run       every read-only check and the plan; writes nothing, submits nothing.
#                   The only action allowed from a draft (uninstalled) kit.
#   --stage-only    guard, stage, verify and record under a NEW run root; no sbatch.
#   --submit --authorized-node-hours X
#                   stage, then submit only if the run's cost cap (nodes x time limit,
#                   downstream included) is <= X, the figure the PI authorized.
#
# Order: kit identity -> submitter env -> carried bytes -> mirror -> run identity ->
# S1 guard (before the first write) -> stage -> blob check -> wrapper -> config ->
# resolved-settings gate -> records -> [submit].
set -euo pipefail
KIT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
# shellcheck source=kit_common.sh
source "$KIT_ROOT/bin/kit_common.sh"

KIND=""; ACTION=dry-run; DATE=""; MOCK=""; VARIANT=""; QSOCAT_NAME=""; TRUTH_NAME=""
TRIAL=""; WALLTIME=""; AUTH_NH=""; NULL_RUN=""
while [ $# -gt 0 ]; do
    case "$1" in
        --gate-a) KIND=gate-a; shift ;;
        --campaign) KIND=campaign; shift ;;
        --dry-run) ACTION=dry-run; shift ;;
        --stage-only) ACTION=stage-only; shift ;;
        --submit) ACTION=submit; shift ;;
        --authorized-node-hours) AUTH_NH="$2"; shift 2 ;;
        --date) DATE="$2"; shift 2 ;;
        --mock) MOCK="$2"; shift 2 ;;
        --variant) VARIANT="$2"; shift 2 ;;
        --null-run) NULL_RUN=--null-run; shift ;;
        --qsocat-name) QSOCAT_NAME="$2"; shift 2 ;;
        --truth-name) TRUTH_NAME="$2"; shift 2 ;;
        --trial) TRIAL="$2"; shift 2 ;;
        --walltime) WALLTIME="$2"; shift 2 ;;
        *) kit_die "unknown argument: $1" ;;
    esac
done
[[ "$DATE" =~ ^20[0-9]{6}$ ]] || kit_die "--date YYYYMMDD is required (the run identity is never date-derived)"

# --- 1. identity, environment, pinned bytes, mirror (all read-only) ---------------------
kit_identity
[ "$ACTION" = dry-run ] || [ "$KIT_MODE" = installed ] \
    || kit_die "--$ACTION needs an installed, read-only kit under $CAMPAIGN_CFS_ROOT/launchkits/ (this is $KIT_MODE)"
kit_check_submit_env
kit_verify_carried
kit_verify_mirror
kit_log "kit $KIT_MODE commit=$KIT_COMMIT install=$KIT_INSTALL_SHA256; mirror verified"

# --- 2. run identity and topology -------------------------------------------------------
USER_NAME="$(id -un)"
PS_BASE="/pscratch/sd/${USER_NAME:0:1}/${USER_NAME}"
case "$KIND" in
    gate-a)
        RUN_NAME="${RUN_PREFIX}gateA_v2.8.5_mock-1_${DATE}"
        QOS=debug; TIME=00:30:00; DOWNSTREAM=0 ;;
    campaign)
        [[ "$MOCK" =~ ^[0-9]+$ ]] || kit_die "--mock N is required"
        [ -n "$VARIANT" ] && [ -n "$QSOCAT_NAME" ] && [ -n "$TRUTH_NAME" ] \
            || kit_die "--variant, --qsocat-name and --truth-name are required (CP4 science choices; no defaults)"
        RUN_NAME="${RUN_PREFIX}v3.0.6_mock-${MOCK}_${VARIANT}_${DATE}${TRIAL:+_trial}"
        if [ -n "$TRIAL" ]; then QOS=debug; TIME=00:30:00; DOWNSTREAM=0
        else QOS=regular; TIME="${WALLTIME:-$PROD_WALLTIME}"; DOWNSTREAM=1; fi ;;
    *) kit_die "choose --gate-a or --campaign" ;;
esac
RUN_ROOT="$PS_BASE/$RUN_NAME"; CODE="$RUN_ROOT/code"; PROV="$RUN_ROOT/provenance"
export KIT_ROOT KIT_RUN_ROOT="$RUN_ROOT" KIT_RUN_NAME="$RUN_NAME" KIT_CODE_ROOT="$CODE"

# --- 3. S1 write-scope guard: before anything is written -------------------------------
kit_guard run "$RUN_ROOT" || kit_die "write guard refused the run root"
kit_guard_fresh "$RUN_ROOT" || kit_die "run root exists; a run identity is used once (no reuse, no resume)"
kit_log "run root allowed and new: $RUN_ROOT"

# --- 4. config (dry-run: generated in memory, checked against the read-only mirror) -----
if [ "$ACTION" = dry-run ]; then CHECK_CODE="$MIRROR/source"; else CHECK_CODE="$CODE"; fi
gen_config () {   # $1 = config destination, $2 = manifest destination
    python3 "$KIT_ROOT/bin/make_mock_config.py" --kit-root "$KIT_ROOT" --run-root "$RUN_ROOT" \
        --mock "$MOCK" --variant "$VARIANT" $NULL_RUN --qsocat-name "$QSOCAT_NAME" --truth-name "$TRUTH_NAME" \
        ${TRIAL:+--trial "$TRIAL"} ${3:+--hash-catalogs} --out-config "$1" --out-manifest "$2"
}

if [ "$ACTION" != dry-run ]; then
    # --- 5. stage (first write) ----------------------------------------------------------
    mkdir -p "$CODE" "$PROV"
    cp -a --no-preserve=ownership "$MIRROR/source/." "$CODE/"
    chmod -R u+w "$CODE"
    kit_verify_staged_tree "$CODE"
    install -m 755 "$KIT_ROOT/slurm/submit_desi_mock_nersc.hardened.sh" "$CODE/slurm/nersc/production/submit_desi_mock_nersc.sh"
    [ "$(kit_sha "$CODE/slurm/nersc/production/submit_desi_mock_nersc.sh")" = "$WRAPPER_SHA256" ] || kit_die "installed wrapper hash"
    [ "$(kit_sha "$CODE/slurm/nersc/production/launch_nersc.sh")" = "$LAUNCHER_SHA256" ] || kit_die "launcher hash"
    CONFIG="$PROV/$RUN_NAME.env"
    if [ "$KIND" = gate-a ]; then
        install -m 444 "$KIT_ROOT/config/gate_a_v285_mock1.env" "$CONFIG"
        ( cd "$GATE_A_MOCKDIR" && sha256sum zcat.fits spectra-16/3/383/spectra-16-383.fits spectra-16/3/384/spectra-16-384.fits ) \
            > "$PROV/INPUT_MANIFEST.txt"
    else
        gen_config "$CONFIG" "$PROV/INPUT_MANIFEST.txt" hash
    fi
    cp "$KIT_ROOT/docs/README_PROVENANCE_NOTE.md" "$RUN_ROOT/README_PROVENANCE_NOTE.md"
    [ "$DOWNSTREAM" = 1 ] && cp "$KIT_ROOT/bin/downstream_batch.sh" "$RUN_ROOT/downstream_batch.sh"
else
    CFG_TEXT=""
    if [ "$KIND" = gate-a ]; then CONFIG="$KIT_ROOT/config/gate_a_v285_mock1.env"
    else CONFIG="(dry-run: generated in memory)"; CFG_TEXT="$(gen_config - /dev/stderr)"; fi
fi

# --- 6. resolved-settings gate: clean == inherited == 2lpt1_nersc_v1.env baseline --------
RS="$KIT_ROOT/bin/resolved_settings.sh"
rs ()   { if [ -n "${CFG_TEXT:-}" ]; then bash "$RS" "$@" <(printf '%s\n' "$CFG_TEXT") "$CHECK_CODE"
          else bash "$RS" "$@" "$CONFIG" "$CHECK_CODE"; fi; }
cfgv () { if [ -n "${CFG_TEXT:-}" ]; then sed -n "s/^$1=//p" <<< "$CFG_TEXT"; else sed -n "s/^$1=//p" "$CONFIG"; fi; }
BASE="$(bash "$RS" "$CHECK_CODE/slurm/nersc/production/2lpt1_nersc_v1.env" "$CHECK_CODE")"
CLEAN="$(rs)"; INHER="$(rs --inherit)"; PATHS="$(rs --paths)"
if [ "$BASE" != "$CLEAN" ] || [ "$CLEAN" != "$INHER" ]; then
    diff <(echo "$BASE") <(echo "$CLEAN") >&2 || true
    diff <(echo "$CLEAN") <(echo "$INHER") >&2 || true
    kit_die "resolved science settings differ from the 2lpt1_nersc_v1.env baseline or from the inherited environment"
fi
kit_log "resolved science settings: $(echo "$BASE" | wc -l) knobs identical to the 2LPT-1 baseline (clean and inherited env)"
getp () { sed -n "s/^$1=//p" <<< "$PATHS"; }
for kv in LEARNED_FILE:models/phase2_result.h5 DLA_SAMPLES_FILE:grids/pw_samples_a3_172_225_50000.mat \
          SUB_DLA_SAMPLES_FILE:grids/subdla_samples_a03_191_200_50000.mat CATALOG_NAME:catalogs/catalog.mat \
          LOS_CATALOG:catalogs/los_catalog DLA_CATALOG:catalogs/dla_catalog; do
    [ "$(kit_canon "$(getp "${kv%%:*}")")" = "$(kit_canon "$MIRROR/${kv#*:}")" ] || kit_die "${kv%%:*} is not the pinned mirror artifact"
done
[ "$(getp OUTDIR)" = "$RUN_ROOT/outputs/" ] || kit_die "OUTDIR must be $RUN_ROOT/outputs/ (got $(getp OUTDIR))"
[ "$(getp NERSC_ENV_SETUP)" = "source $KIT_ROOT/bin/runtime_env.sh" ] || kit_die "NERSC_ENV_SETUP is not the kit runtime"
case "$KIT_ROOT" in *,*) kit_die "kit path contains a comma (sbatch --export would split it)" ;; esac
N_POS="$(getp OUTER_MAX_INDEX)"
LSTART="$(cfgv KIT_LAUNCH_START)"; LEND="$(cfgv KIT_LAUNCH_END)"; LWIN="$(cfgv KIT_LAUNCH_WINDOW)"
NJOBS="$(cfgv KIT_EXPECT_JOBS)"; NTASKS="$(getp NERSC_NTASKS)"
H="$((10#${TIME%%:*}))"; M="${TIME#*:}"; M="$((10#${M%%:*}))"
CAP="$(awk -v j="$NJOBS" -v h="$H" -v m="$M" -v d="$DOWNSTREAM" 'BEGIN{printf "%.2f", j*(h+m/60) + d*0.25*4}')"

cat <<EOF
[kit] ---------------------------------------------------------------- plan
[kit] run        : $RUN_NAME
[kit] run root   : $RUN_ROOT
[kit] input      : $(getp MOCKDIR)
[kit] positions  : $N_POS total; launch [$LSTART,$LEND) window=$LWIN -> $NJOBS job(s), N${NTASKS}xW8
[kit] slurm      : -A desi -q $QOS -C cpu -t $TIME, 1 node/job$( [ "$DOWNSTREAM" = 1 ] && echo "; downstream: shared, 32 cores, 4 h" )
[kit] cost cap   : $CAP node-hours (nodes x time limit; not an estimate, not an authorization)
[kit] action     : $ACTION
[kit] ------------------------------------------------------------------------
EOF
[ "$ACTION" = dry-run ] && { kit_log "dry-run: nothing written, nothing submitted"; exit 0; }

# --- 7. records ---------------------------------------------------------------------------
{
    echo "# staged $(date -u +%Y-%m-%dT%H:%M:%SZ) by $USER_NAME on $(hostname -s)"
    echo "SCIENCE_CODE_SHA=$SCIENCE_SHA"
    echo "KIT_COMMIT=$KIT_COMMIT"
    echo "KIT_INSTALL_SHA256=$KIT_INSTALL_SHA256"
    echo "KIT_ROOT=$KIT_ROOT"
    echo "MIRROR=$MIRROR"
    echo "MIRROR_SUMS_SHA256=$MIRROR_SUMS_SHA256"
    echo "CODE_ROOT=$CODE"
    echo "CONFIG=$CONFIG"
    echo "CONFIG_SHA256=$(kit_sha "$CONFIG")"
    echo "INPUT_MANIFEST_SHA256=$(kit_sha "$PROV/INPUT_MANIFEST.txt")"
    echo "WRAPPER=hardened"
    echo "WRAPPER_SHA256=$(kit_sha "$CODE/slurm/nersc/production/submit_desi_mock_nersc.sh")"
    echo "LAUNCHER_SHA256=$(kit_sha "$CODE/slurm/nersc/production/launch_nersc.sh")"
    echo "LIBCERF_SHA256=$LIBCERF_SHA256"
    echo "DESI_ENV=$DESI_ENV_VERSION"
    echo "TOPOLOGY=start=$LSTART,end=$LEND,window=$LWIN,walltime=$TIME,qos=$QOS,ntasks=$NTASKS"
    echo "EXPECT_POSITIONS=$N_POS"
    echo "EXPECT_JOBS=$NJOBS"
    echo "COST_CAP_NODE_HOURS=$CAP"
    echo "RESOLVED_SCIENCE_SHA256=$(echo "$BASE" | sha256sum | awk '{print $1}')"
} > "$PROV/STAGED.env"
echo "$BASE" > "$PROV/RESOLVED_SETTINGS.txt"
echo "$PATHS" > "$PROV/RESOLVED_PATHS.txt"
kit_log "staged; records in $PROV"
[ "$ACTION" = stage-only ] && { kit_log "--stage-only: not submitting"; exit 0; }

# --- 8. submit (needs the PI-authorized figure) ----------------------------------------
[[ "$AUTH_NH" =~ ^[0-9]+([.][0-9]+)?$ ]] || kit_die "--submit needs --authorized-node-hours <figure from the PI's authorization>"
awk -v c="$CAP" -v a="$AUTH_NH" 'BEGIN{exit !(c <= a)}' || kit_die "cost cap $CAP exceeds the authorized $AUTH_NH node-hours"
COMMITTED="$(squeue -u "$USER_NAME" -h -o '%D %l' | awk '{n=$1; split($2,t,/[-:]/); h=(length(t)==4? t[1]*24+t[2]+t[3]/60 : (length(t)==3? t[1]+t[2]/60 : t[1]/60)); s+=n*h} END{printf "%.2f", s+0}')"
kit_log "already queued/running (nodes x time limit): $COMMITTED node-hours"
( cd "$RUN_ROOT" && OUTDIR="$RUN_ROOT/outputs/" bash "$CODE/slurm/nersc/production/launch_nersc.sh" "$CONFIG" \
      --start "$LSTART" --end "$LEND" --window "$LWIN" --time "$TIME" --qos "$QOS" ) 2>&1 | tee "$PROV/LAUNCH.log"
grep -oE 'Submitted batch job [0-9]+' "$PROV/LAUNCH.log" | awk '{print $4}' > "$PROV/FINDER_JOB_IDS.txt"
NSUB="$(grep -c . "$PROV/FINDER_JOB_IDS.txt" || true)"
[ "$NSUB" = "$NJOBS" ] || kit_die "submitted $NSUB of $NJOBS finder jobs — STOP and report to the PI (no automatic retry or cancel)"
DSJ=none
if [ "$DOWNSTREAM" = 1 ]; then
    DSJ="$(sbatch --parsable --chdir="$RUN_ROOT" --dependency="afterany:$(paste -sd: "$PROV/FINDER_JOB_IDS.txt")" \
        --export="ALL,RUN=$RUN_ROOT,RELEASE=v3.0.6,FROZEN_SHA=$SCIENCE_SHA" "$RUN_ROOT/downstream_batch.sh")"
    echo "$DSJ" > "$PROV/DOWNSTREAM_JOB_ID.txt"
fi
{
    echo "# submitted $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "FINDER_JOB_IDS=$(paste -sd' ' "$PROV/FINDER_JOB_IDS.txt")"
    echo "DOWNSTREAM_JOB_ID=$DSJ"
    echo "COST_CAP_NODE_HOURS=$CAP"
    echo "AUTHORIZED_NODE_HOURS=$AUTH_NH"
    echo "COMMITTED_BEFORE_SUBMIT_NODE_HOURS=$COMMITTED"
} > "$PROV/LAUNCH.env"
kit_log "submitted: finder $(paste -sd' ' "$PROV/FINDER_JOB_IDS.txt"); downstream $DSJ. Update the control board now."

#!/usr/bin/env bash
# launchkit/bin/deliver.sh — durable copy of a finished run from PSCRATCH to the campaign CFS area.
#
#   production (after the coordinator's QA; about 200 GB; never on a login node):
#     sbatch -A desi -q xfer -t 12:00:00 --chdir=<run root> --export=ALL,KIT_ROOT=<kit> \
#            <kit>/bin/deliver.sh --kind production --run <run root>
#   Gate-A validation record (about 25 MB; login node OK):
#     bash <kit>/bin/deliver.sh --kind validation --run <gate-A run root>
#
# The destination is derived, never typed:
#   production -> $CAMPAIGN_CFS_ROOT/production/qq_desi_y5_v3.0.6/mock-<N>/<variant>/<RUN>/{bundle,processed,provenance}
#   validation -> $CAMPAIGN_CFS_ROOT/validation/gate-a/<RUN>/{outputs,provenance}
# Steps: S1 guard on source and destination -> destination must not exist -> sha256 of every
# source file -> copy into <dest>.incoming.<id> -> verify there -> read-only -> atomic rename ->
# verify again -> DELIVERY.env in the run's provenance on PSCRATCH.
# Slurm options are on the sbatch command line above (xfer QOS; NERSC documents it as uncharged).
set -euo pipefail
KIT_ROOT="$(cd "${KIT_ROOT:-$(dirname "${BASH_SOURCE[0]}")/..}" && pwd -P)"
# shellcheck source=kit_common.sh
source "$KIT_ROOT/bin/kit_common.sh"

KIND=""; RUN=""
while [ $# -gt 0 ]; do
    case "$1" in
        --kind) KIND="$2"; shift 2 ;;
        --run) RUN="$(kit_canon "$2")"; shift 2 ;;
        *) kit_die "unknown argument: $1" ;;
    esac
done
[ -d "$RUN/provenance" ] || kit_die "--run must be a staged run root"
kit_guard run "$RUN" || kit_die "source run root refused by the write guard"
NAME="$(basename "$RUN")"
STAGED="$RUN/provenance/STAGED.env"
case "$KIND" in
    production)
        [ -n "${SLURM_JOB_ID:-}" ] || kit_die "production delivery runs as an xfer-QOS job, not on a login node"
        [[ "$NAME" =~ ^${RUN_PREFIX}v3\.0\.6_mock-([0-9]+)_(matterhorn-[0-9]+)_[0-9]{8}$ ]] || kit_die "not a full campaign run: $NAME"
        DEST="$CAMPAIGN_CFS_ROOT/production/qq_desi_y5_v3.0.6/mock-${BASH_REMATCH[1]}/${BASH_REMATCH[2]}/$NAME"
        grep -q '^DOWNSTREAM_JOB_ID=[0-9]' "$RUN/provenance/LAUNCH.env" || kit_die "no downstream job recorded"
        [ -s "$RUN/provenance/DOWNSTREAM.env" ] || kit_die "downstream did not finish (no DOWNSTREAM.env); QA first" ;;
    validation)
        [[ "$NAME" =~ ^${RUN_PREFIX}gateA_ ]] || kit_die "not a Gate-A run: $NAME"
        [ -s "$RUN/provenance/gate_a/GATE_A_REPORT.json" ] || kit_die "run gate_a_compare.py first"
        DEST="$CAMPAIGN_CFS_ROOT/validation/gate-a/$NAME" ;;
    *) kit_die "--kind production|validation" ;;
esac
TMP="$DEST.incoming.${SLURM_JOB_ID:-login$$}"
for t in "$DEST" "$TMP"; do
    kit_guard deliver "$t" || kit_die "destination refused by the write guard"
    kit_guard_fresh "$t" || kit_die "destination exists; deliveries never overwrite"
done

# source -> destination-relative path, one per line
LIST="$(
  if [ "$KIND" = production ]; then
    ( cd "$RUN/combined_catalog" && find . -type f -printf 'combined_catalog/%P\tbundle/%P\n' )
    ( cd "$RUN/outputs/figures/processed" && find . -maxdepth 1 -type f -name 'processed-spectra-16-*.h5' -printf 'outputs/figures/processed/%P\tprocessed/%P\n' )
    ( cd "$RUN/outputs" && find . -maxdepth 1 -type f \( -name 'dlacat-*-mockcat-*-*.fits' -o -name combined_dlacat.fits \) -printf 'outputs/%P\tprocessed/%P\n' )
    ( cd "$RUN/outputs" && find . -maxdepth 1 -type f -name '*.env' -printf 'outputs/%P\tprovenance/outputs/%P\n' )
    ( cd "$RUN/outputs/logs" && find . -type f -printf 'outputs/logs/%P\tprovenance/finder_logs/%P\n' )
  else
    ( cd "$RUN/outputs" && find . -type f -printf 'outputs/%P\toutputs/%P\n' )
  fi
  ( cd "$RUN/provenance" && find . -type f -printf 'provenance/%P\tprovenance/%P\n' )
  ( cd "$RUN/code/slurm/nersc/production/logs" && find . -type f -name '*.log' -printf 'code/slurm/nersc/production/logs/%P\tprovenance/slurm_logs/%P\n' )
  ( cd "$RUN" && find . -maxdepth 1 -type f -printf '%P\tprovenance/run_root/%P\n' )
)"
N="$(grep -c . <<< "$LIST")"
BYTES="$(cut -f1 <<< "$LIST" | ( cd "$RUN" && xargs -d '\n' stat -c %s ) | awk '{s+=$1} END{print s+0}')"
[ "$KIND" = production ] || [ "$BYTES" -lt 1000000000 ] || kit_die "validation record is $BYTES bytes (>1 GB); refusing on a login node"
kit_log "delivering $N files, $BYTES bytes: $RUN -> $DEST"

( umask 0027; mkdir -p "$(dirname "$DEST")" "$TMP" )
SUMS="$TMP/SHA256SUMS"
while IFS=$'\t' read -r src dst; do
    ( umask 0027; mkdir -p "$TMP/$(dirname "$dst")" )
    cp --preserve=timestamps -- "$RUN/$src" "$TMP/$dst"
    printf '%s  %s\n' "$(kit_sha "$RUN/$src")" "$dst" >> "$SUMS"   # hash of the SOURCE file
done <<< "$LIST"
( cd "$TMP" && sha256sum -c --quiet SHA256SUMS ) || { kit_die "checksum verification failed at the destination ($TMP left for inspection)"; }
chmod -R a-w "$TMP"
mv -T "$TMP" "$DEST"
( cd "$DEST" && sha256sum -c --quiet SHA256SUMS ) || kit_die "post-rename verification failed"
{
    echo "# delivered $(date -u +%Y-%m-%dT%H:%M:%SZ) by $(id -un) job=${SLURM_JOB_ID:-login}"
    echo "DELIVERY_KIND=$KIND"
    echo "DELIVERED_TO=$DEST"
    echo "DELIVERED_FILES=$N"
    echo "DELIVERED_BYTES=$BYTES"
    echo "DELIVERED_SUMS_SHA256=$(kit_sha "$DEST/SHA256SUMS")"
} > "$RUN/provenance/DELIVERY.env"
kit_log "delivered and verified ($N files): $DEST — update the control board"

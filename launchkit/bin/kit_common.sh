# launchkit/bin/kit_common.sh — shared helpers for kit entry points (sourced library).
# The caller sets KIT_ROOT before sourcing. Sourcing pulls in pins.env and kit_guard.sh.

# shellcheck source=../pins.env
source "$KIT_ROOT/pins.env"
# shellcheck source=kit_guard.sh
source "$KIT_ROOT/bin/kit_guard.sh"

kit_die () { echo "[kit] FATAL: $*" >&2; exit 1; }
kit_log () { echo "[kit] $*"; }
kit_sha () { sha256sum -- "$1" | awk '{print $1}'; }

# Kit identity. An installed kit (CP2) lives at $CAMPAIGN_CFS_ROOT/launchkits/kit-<sha12>/,
# is read-only, and carries KIT_COMMIT + INSTALL_MANIFEST.sha256 written by install_kit.sh.
# Anything else is a DRAFT: allowed for --dry-run only.
kit_identity () {
    local canon; canon="$(kit_canon "$KIT_ROOT")"
    KIT_MODE=draft; KIT_COMMIT=DRAFT; KIT_INSTALL_SHA256=none
    if [[ "$canon" =~ ^${CAMPAIGN_CFS_ROOT}/launchkits/kit-([0-9a-f]{12})$ ]]; then
        local sha12="${BASH_REMATCH[1]}"
        [ -s "$KIT_ROOT/KIT_COMMIT" ] && [ -s "$KIT_ROOT/INSTALL_MANIFEST.sha256" ] \
            || kit_die "installed kit is missing KIT_COMMIT or INSTALL_MANIFEST.sha256"
        KIT_COMMIT="$(tr -d '[:space:]' < "$KIT_ROOT/KIT_COMMIT")"
        [ "${KIT_COMMIT:0:12}" = "$sha12" ] || kit_die "kit folder $sha12 does not match KIT_COMMIT $KIT_COMMIT"
        ( cd "$KIT_ROOT" && sha256sum -c --quiet INSTALL_MANIFEST.sha256 ) \
            || kit_die "installed kit fails its INSTALL_MANIFEST — do not run; never edit an installed kit"
        [ -z "$(find "$KIT_ROOT" -perm /222 ! -type l -print -quit)" ] \
            || kit_die "installed kit has writable files; it must be read-only"
        KIT_INSTALL_SHA256="$(kit_sha "$KIT_ROOT/INSTALL_MANIFEST.sha256")"
        KIT_MODE=installed
    fi
    export KIT_MODE KIT_COMMIT KIT_INSTALL_SHA256
}

# Submit-side environment. Jobs inherit the submitting shell (sbatch --export=ALL), so a
# collaborator's PYTHONPATH, conda env or preloaded DESI stack would leak into the finder.
kit_check_submit_env () {
    case "${PYTHONPATH:-}" in
        ""|"$PYTHONPATH_ALLOWED") ;;
        *) kit_die "PYTHONPATH must be unset or exactly $PYTHONPATH_ALLOWED (found: $PYTHONPATH)" ;;
    esac
    [ -z "${CONDA_PREFIX:-}" ] || kit_die "an active conda environment is loaded (CONDA_PREFIX=$CONDA_PREFIX); use a clean login shell"
    [ -z "${DESICONDA:-}${DESIMODULES:-}" ] || kit_die "a DESI environment is preloaded; use a clean login shell (the kit loads $DESI_ENV_VERSION inside the job)"
    [ -z "${KIT_RUNTIME_MODE:-}" ] || kit_die "KIT_RUNTIME_MODE is a static-QA switch and must not be set for a real run"
}

# The frozen mirror: checksum of its checksum list, then every file (about 109 MB, login OK).
kit_verify_mirror () {
    [ "$(kit_sha "$MIRROR/SHA256SUMS")" = "$MIRROR_SUMS_SHA256" ] \
        || kit_die "mirror SHA256SUMS hash differs from the pin — mirror changed; STOP"
    ( cd "$MIRROR" && sha256sum -c --quiet SHA256SUMS ) || kit_die "mirror integrity check failed; STOP"
    local f pin
    for f in models/phase2_result.h5:MODEL_SHA256 grids/pw_samples_a3_172_225_50000.mat:PW_GRID_SHA256 \
             grids/subdla_samples_a03_191_200_50000.mat:SUBDLA_GRID_SHA256 catalogs/catalog.mat:CATALOG_MAT_SHA256 \
             catalogs/los_catalog:LOS_CATALOG_SHA256 catalogs/dla_catalog:DLA_CATALOG_SHA256 \
             source/gpy_dla_detection/_voigt.so:VOIGT_SO_SHA256 \
             source/slurm/nersc/production/launch_nersc.sh:LAUNCHER_SHA256; do
        pin="${f##*:}"
        grep -q "^${!pin}  ${f%%:*}\$" "$MIRROR/SHA256SUMS" || kit_die "mirror SHA256SUMS does not list ${f%%:*} at the pinned hash"
    done
}

# Kit-carried bytes match their pins.
kit_verify_carried () {
    [ "$(kit_sha "$KIT_ROOT/slurm/submit_desi_mock_nersc.hardened.sh")" = "$WRAPPER_SHA256" ] || kit_die "kit wrapper hash differs from pin"
    [ "$(kit_sha "$KIT_ROOT/lib/libcerf.so.2.5")" = "$LIBCERF_SHA256" ] || kit_die "kit libcerf hash differs from pin"
    [ "$(readlink "$KIT_ROOT/lib/libcerf.so.2")" = "libcerf.so.2.5" ] || kit_die "lib/libcerf.so.2 must link to libcerf.so.2.5"
}

# Staged tree == 891db99, blob by blob (provenance/SOURCE_GIT_BLOBS.txt in the mirror),
# plus the one untracked build product _voigt.so by sha256.
kit_verify_staged_tree () {
    local code="$1" list n bad
    list="$(grep -v '^#' "$MIRROR/provenance/SOURCE_GIT_BLOBS.txt" | grep .)"
    n="$(printf '%s\n' "$list" | wc -l)"
    # line format: <40-hex blob><2 spaces><path>; --no-filters so no repo attributes apply
    bad="$(paste -d' ' <(printf '%s\n' "$list" | cut -c1-40) \
                       <(printf '%s\n' "$list" | cut -c43- | sed "s|^|$code/|" | git hash-object --no-filters --stdin-paths) \
           | awk '$1 != $2' | wc -l)"
    [ "$bad" -eq 0 ] || kit_die "staged tree differs from $SCIENCE_SHA ($bad of $n blobs differ)"
    local listed="$n"
    [ "$(kit_sha "$code/gpy_dla_detection/_voigt.so")" = "$VOIGT_SO_SHA256" ] || kit_die "staged _voigt.so hash differs from pin"
    kit_log "staged tree = $SCIENCE_SHA ($listed/$listed blobs) + pinned _voigt.so"
}

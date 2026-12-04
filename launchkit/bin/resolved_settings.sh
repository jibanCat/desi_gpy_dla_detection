#!/usr/bin/env bash
# launchkit/bin/resolved_settings.sh — print what a finder config resolves to.
#
#   resolved_settings.sh [--inherit] [--paths] <config.env> <code_root>
#
# Sources the config in a subshell as launch_nersc.sh does (REPO_ROOT=<code_root>) and prints
# KEY=VALUE lines. Read-only: sourcing the chain only sets variables.
#   default    science knobs the wrapper receives, in a clean environment (env -i)
#   --inherit  the same, in the caller's environment = what the launcher will really see.
#              The chain uses ${VAR:-default}, so an exported VAR in the submitting shell would
#              silently replace a science default. Stage requires clean == inherited == baseline.
#   --paths    artifact, input and plumbing paths instead of science knobs
set -euo pipefail
INHERIT=0; PATHS=0
while [ "${1:-}" = --inherit ] || [ "${1:-}" = --paths ]; do
    [ "$1" = --inherit ] && INHERIT=1; [ "$1" = --paths ] && PATHS=1; shift
done
CONFIG="${1:?config}"; CODE="${2:?code root}"

SCIENCE_KEYS=(MODE PREV_TAU_0 PREV_BETA LOADING_MIN_LAMBDA LOADING_MAX_LAMBDA
    NORMALIZATION_MIN_LAMBDA NORMALIZATION_MAX_LAMBDA MIN_LAMBDA MAX_LAMBDA DLAMBDA K
    NUM_FOREST_LINES NUM_LINES MIN_Z_SEPARATION MAX_Z_CUT MIN_Z_CUT MAX_NOISE_VARIANCE MAX_DLAS
    SINGLE_ABSORBER_MODEL FILTER_LOW_LIKELIHOOD FILTER_N_INITIAL_FLOOR FILTER_EMPTY_MASK_FALLTHROUGH
    NUM_DLA_SAMPLES NUM_SUBDLA_SAMPLES MAX_WORKERS BATCH_SIZE PLOT_FIGURES BALMASK PROGRAM SURVEY
    ENABLE_TAU_EB TAU_EB_OBJECTIVE EARLY_STOP_MODE PAIR_PRIOR_MODE DLA_BIAS TRUTH_NHI_MIN)
PATH_KEYS=(LEARNED_FILE DLA_SAMPLES_FILE SUB_DLA_SAMPLES_FILE CATALOG_NAME LOS_CATALOG DLA_CATALOG
    MOCKDIR QSOCAT TRUTH_CAT BAL_CAT RELEASE OUTDIR NERSC_ENV_SETUP OUTER_MAX_INDEX NERSC_NTASKS)
if [ "$PATHS" = 1 ]; then KEYS=("${PATH_KEYS[@]}"); else KEYS=("${SCIENCE_KEYS[@]}"); fi

if [ "$INHERIT" = 1 ]; then RUNNER=(env); else
    RUNNER=(env -i PATH=/usr/bin:/bin HOME="$HOME" USER="${USER:-}"
            KIT_ROOT="${KIT_ROOT:-/nonexistent}" KIT_RUN_ROOT="${KIT_RUN_ROOT:-/nonexistent}"
            KIT_RUN_NAME="${KIT_RUN_NAME:-resolved-settings}")
fi
"${RUNNER[@]}" bash -c '
    set -uo pipefail
    REPO_ROOT="$1"; shift; CONFIG="$1"; shift
    # shellcheck disable=SC1090
    source "$CONFIG"
    for k in "$@"; do printf "%s=%s\n" "$k" "${!k-<unset>}"; done
' _ "$CODE" "$CONFIG" "${KEYS[@]}"

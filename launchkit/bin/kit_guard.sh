# launchkit/bin/kit_guard.sh — S1 write-scope guard (sourced library, no side effects).
#
# Every kit entry point calls `kit_guard <purpose> <path>` on each write target BEFORE its
# first write, and `kit_guard_fresh <path>` before creating a new run/delivery root.
# Checks are on the canonical path (symlinks resolved, so /global/cfs/projectdirs/desi/...
# and /global/cfs/cdirs/desi/... aliases cannot bypass a deny entry).
#
# Order: deny list first, then the per-purpose allow list. Anything not allowed is refused.
#   run      -> /pscratch/sd/<u>/<user>/finder-2lpt-v1_<name>[/...]       (submitter's own scratch)
#   deliver  -> <CAMPAIGN_CFS_ROOT>/production/... or .../validation/...   (campaign owner only)
#   install  -> <CAMPAIGN_CFS_ROOT>/launchkits/kit-<sha12>[/...]           (campaign owner only)
# Needs pins.env sourced first (CAMPAIGN_CFS_ROOT, CAMPAIGN_OWNER, RUN_PREFIX).

# Shared inputs and protected products. Prefix entries end in "/".
KIT_GUARD_DENY_PREFIX=(
    "/global/cfs/cdirs/desicollab/mocks/"                                  # shared inputs: v3.0.6, Gate-A v2.8.5
    "/global/cfs/cdirs/desicollab/science/"                                # shared inputs: v2.8.6 (2LPT-200 input)
    "/global/cfs/cdirs/desicollab/users/jibancat/DLA/finder_mirror/"       # frozen mirror
    "/global/cfs/cdirs/desicollab/users/jibancat/DLA/2lpt/"                # existing 2LPT bundles incl. 2LPT-200
    "/global/cfs/cdirs/desicollab/users/jibancat/DLA/finder-2lpt-v1/references/"  # preserved Gate-A reference
)
# Historical PSCRATCH roots (2LPT-200 and other historical production roots, pilot roots).
KIT_GUARD_DENY_GLOB=(
    "/pscratch/sd/j/jibancat/nersc_prod_*"
    "/pscratch/sd/j/jibancat/pilot_*"
)

_kit_guard_fail () { echo "[kit-guard] REFUSING ($1): $2" >&2; return 1; }

kit_canon () { readlink -m -- "$1"; }

kit_guard () {
    local purpose="$1" raw="$2" p user root sub
    [ -n "$raw" ] || { _kit_guard_fail "$purpose" "empty path"; return 1; }
    case "$raw" in /*) ;; *) _kit_guard_fail "$purpose" "not an absolute path: $raw"; return 1 ;; esac
    p="$(kit_canon "$raw")"
    user="$(id -un)"

    local d g
    for d in "${KIT_GUARD_DENY_PREFIX[@]}"; do
        case "$p/" in "$d"*) _kit_guard_fail "$purpose" "$p is under protected path $d"; return 1 ;; esac
    done
    for g in "${KIT_GUARD_DENY_GLOB[@]}"; do
        # shellcheck disable=SC2053
        case "$p" in $g|$g/*) _kit_guard_fail "$purpose" "$p is a protected historical root ($g)"; return 1 ;; esac
    done

    case "$purpose" in
        run)
            root="/pscratch/sd/${user:0:1}/${user}/"
            case "$p" in "$root"*) ;; *) _kit_guard_fail run "$p is not in your own scratch $root"; return 1 ;; esac
            sub="${p#"$root"}"; sub="${sub%%/*}"
            [[ "$sub" =~ ^${RUN_PREFIX}[A-Za-z0-9._-]+$ ]] \
                || { _kit_guard_fail run "run root '$sub' does not match ${RUN_PREFIX}<name>"; return 1; }
            ;;
        deliver|install)
            [ "$user" = "$CAMPAIGN_OWNER" ] \
                || { _kit_guard_fail "$purpose" "only $CAMPAIGN_OWNER writes under $CAMPAIGN_CFS_ROOT"; return 1; }
            [ "$(stat -c %U "$CAMPAIGN_CFS_ROOT" 2>/dev/null)" = "$user" ] \
                || { _kit_guard_fail "$purpose" "$CAMPAIGN_CFS_ROOT missing or not owned by $user"; return 1; }
            if [ "$purpose" = deliver ]; then
                case "$p/" in
                    "$CAMPAIGN_CFS_ROOT/production/"?*|"$CAMPAIGN_CFS_ROOT/validation/"?*) ;;
                    *) _kit_guard_fail deliver "$p is not under $CAMPAIGN_CFS_ROOT/{production,validation}/"; return 1 ;;
                esac
            else
                [[ "$p" =~ ^${CAMPAIGN_CFS_ROOT}/launchkits/kit-[0-9a-f]{12}(/.*)?$ ]] \
                    || { _kit_guard_fail install "$p is not $CAMPAIGN_CFS_ROOT/launchkits/kit-<sha12>"; return 1; }
            fi
            ;;
        *) _kit_guard_fail "$purpose" "unknown purpose"; return 1 ;;
    esac
    return 0
}

# A new run or delivery root must not exist yet: no reuse, no overwrite, no resume.
kit_guard_fresh () {
    local p; p="$(kit_canon "$1")"
    [ ! -e "$p" ] && [ ! -L "$p" ] || { _kit_guard_fail fresh "$p already exists"; return 1; }
}

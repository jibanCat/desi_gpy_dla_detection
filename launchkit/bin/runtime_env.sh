# launchkit/bin/runtime_env.sh — kit-controlled runtime environment (sourced, never executed).
#
# The kit sets NERSC_ENV_SETUP="source <kit>/bin/runtime_env.sh". The frozen wrapper evals it in
# its DRIVER branch on the compute node, before `srun`; the srun tasks inherit the result.
# The kit downstream job sources it too. Any failed check calls `exit 1`: the job stops before
# any science runs. There is no fallback path.
#
# What it does, in order:
#   1. rejects an inherited PYTHONPATH (except NERSC's pymon), conda env or preloaded DESI stack;
#   2. removes every user-home entry from LD_LIBRARY_PATH;
#   3. loads the pinned DESI stack (main-2.3.1) and sets PYTHONNOUSERSITE=1;
#   4. prepends the kit's lib/ (byte-identical libcerf.so.2.5) to LD_LIBRARY_PATH;
#   5. checks: kit libcerf hash, _voigt.so hash, ldd resolution, the finder's own import path
#      uses the compiled Voigt, the process actually maps the kit libcerf, nothing from a home dir;
#   6. writes a runtime record to $OUTDIR/logs/runtime_env_<jobid>_<host>.txt.
#
# Inputs: KIT_ROOT (default: this file's kit), KIT_CODE_ROOT (default: $PWD = staged code root,
# which is the job's --chdir), OUTDIR. Only _krt_* names are used so no wrapper/science variable
# is touched. KIT_RUNTIME_MODE=advisory exists for static QA on a login node only (stage refuses it).

_krt_die () { echo "[runtime-env] FATAL: $*" >&2; exit 1; }
_krt_is_home () {   # in advisory mode the draft kit's own lib/ (under HOME) is exempt; nothing else
    local c; c="$(readlink -m -- "$1")"
    [ -n "${_KRT_ALLOW:-}" ] && case "$c/" in "$_KRT_ALLOW"/*) return 1 ;; esac
    case "$c/" in /global/homes/*|/global/u1/*|/global/u2/*) return 0 ;; esac; return 1; }

_krt_kit="$(cd "${KIT_ROOT:-$(dirname "${BASH_SOURCE[0]}")/..}" && pwd -P)"
_krt_code="${KIT_CODE_ROOT:-$PWD}"
_krt_mode="${KIT_RUNTIME_MODE:-enforce}"
# shellcheck source=../pins.env
source "$_krt_kit/pins.env"

# 1. inherited environment
case "${PYTHONPATH:-}" in ""|"$PYTHONPATH_ALLOWED") ;; *) _krt_die "inherited PYTHONPATH not allowed: $PYTHONPATH" ;; esac
[ -z "${CONDA_PREFIX:-}" ] || _krt_die "inherited conda environment: $CONDA_PREFIX"
[ -z "${DESICONDA:-}${DESIMODULES:-}" ] || _krt_die "inherited preloaded DESI environment"
if [ "$_krt_mode" = enforce ]; then
    [ -n "${SLURM_JOB_ID:-}" ] || _krt_die "not inside a Slurm job"
    _krt_is_home "$_krt_kit" && _krt_die "kit is under a home directory: $_krt_kit (run only an installed CFS kit)"
elif [ "$_krt_mode" = advisory ]; then
    echo "[runtime-env] ADVISORY MODE (static QA only): job and kit-location checks are warnings"
    _krt_is_home "$_krt_kit" && echo "[runtime-env] WARNING: kit is under a home directory (draft): $_krt_kit"
else
    _krt_die "unknown KIT_RUNTIME_MODE=$_krt_mode"
fi

# 2. strip user-home library paths
_krt_ld=""
IFS=: read -r -a _krt_parts <<< "${LD_LIBRARY_PATH:-}"
for _krt_p in "${_krt_parts[@]}"; do
    [ -n "$_krt_p" ] || continue
    _krt_is_home "$_krt_p" && { echo "[runtime-env] removed home library path: $_krt_p"; continue; }
    _krt_ld="${_krt_ld:+$_krt_ld:}$_krt_p"
done
export LD_LIBRARY_PATH="$_krt_ld"

# 3. pinned DESI stack
_krt_had_u=0; case $- in *u*) _krt_had_u=1; set +u ;; esac
# shellcheck disable=SC1090
source "$DESI_ENV_SCRIPT" "$DESI_ENV_VERSION" >/dev/null || _krt_die "failed to load $DESI_ENV_SCRIPT $DESI_ENV_VERSION"
[ "$_krt_had_u" = 1 ] && set -u
export PYTHONNOUSERSITE=1

# 4. kit libcerf first
_krt_lib="$(readlink -f "$_krt_kit/lib")"
[ "$_krt_mode" = advisory ] && export _KRT_ALLOW="$_krt_lib" || unset _KRT_ALLOW
export LD_LIBRARY_PATH="$_krt_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 5. checks
_krt_voigt="$_krt_code/gpy_dla_detection/_voigt.so"
[ "$(sha256sum "$_krt_lib/libcerf.so.2.5" | awk '{print $1}')" = "$LIBCERF_SHA256" ] || _krt_die "kit libcerf hash differs from pin"
[ "$(sha256sum "$_krt_voigt" | awk '{print $1}')" = "$VOIGT_SO_SHA256" ] || _krt_die "_voigt.so hash differs from pin: $_krt_voigt"
for _krt_p in ${PYTHONPATH//:/ }; do _krt_is_home "$_krt_p" && _krt_die "home path on PYTHONPATH after env load: $_krt_p"; done
_krt_ldd="$(ldd "$_krt_voigt" 2>&1)" || _krt_die "ldd failed on $_krt_voigt"
# here-strings, not pipes: the wrapper runs with pipefail, where `echo | grep -q` can misreport
grep -q 'not found' <<< "$_krt_ldd" && _krt_die "unresolved library for _voigt.so: $(grep 'not found' <<< "$_krt_ldd")"
_krt_cerf="$(awk '$1=="libcerf.so.2"{print $3}' <<< "$_krt_ldd")"
[ "$(readlink -f "$_krt_cerf")" = "$_krt_lib/libcerf.so.2.5" ] || _krt_die "libcerf.so.2 resolves to '$_krt_cerf', not the kit copy"
for _krt_p in $(awk '/=>/{print $3}' <<< "$_krt_ldd"); do _krt_is_home "$_krt_p" && _krt_die "_voigt.so resolves a library from a home dir: $_krt_p"; done

_krt_py="$( cd "$_krt_code" && python - "$_krt_lib/libcerf.so.2.5" <<'PY' 2>&1
import os, sys, warnings
kit_cerf = sys.argv[1]
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import gpy_dla_detection.dla_gp as m          # the finder's own import path (try/except fallback)
owner = type(getattr(m.voigt_absorption, "__self__", None)).__name__
fallback = [w for w in caught if "C Voigt extension" in str(w.message)]
maps = sorted({l.split()[-1] for l in open("/proc/self/maps") if "libcerf" in l})
allow = os.environ.get("_KRT_ALLOW")      # set only in advisory (static QA) mode
home = [p for p in sys.path + maps if os.path.realpath(p).startswith(("/global/homes/", "/global/u1/", "/global/u2/"))
        and not (allow and os.path.realpath(p).startswith(allow + "/"))]
import numpy, scipy, h5py, astropy, fitsio
print("python", sys.version.split()[0], "numpy", numpy.__version__, "scipy", scipy.__version__,
      "h5py", h5py.__version__, "astropy", astropy.__version__, "fitsio", fitsio.__version__)
print("voigt_owner", owner)
print("voigt_fallback_warnings", len(fallback))
print("libcerf_mapped", ";".join(maps) or "NONE")
print("home_paths", ";".join(home) or "NONE")
ok = owner == "VoigtProfile" and not fallback and [os.path.realpath(p) for p in maps] == [kit_cerf] and not home
print("RUNTIME_CHECK", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
)" || _krt_die "runtime Python check failed:
$_krt_py"

# 6. record
_krt_rec="${KIT_RUNTIME_RECORD:-${OUTDIR:+${OUTDIR%/}/logs/runtime_env_${SLURM_JOB_ID:-nojob}_$(hostname -s).txt}}"
[ -n "$_krt_rec" ] || _krt_die "no OUTDIR to write the runtime record"
{
    echo "# finder-2lpt-v1 runtime record $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "HOST=$(hostname)"
    echo "SLURM_JOB_ID=${SLURM_JOB_ID:-none}"
    echo "SLURMD_NODENAME=${SLURMD_NODENAME:-none}"
    echo "KIT_ROOT=$_krt_kit"
    echo "KIT_COMMIT=${KIT_COMMIT:-unknown}"
    echo "KIT_INSTALL_SHA256=${KIT_INSTALL_SHA256:-unknown}"
    echo "KIT_RUNTIME_MODE=$_krt_mode"
    echo "SCIENCE_SHA=$SCIENCE_SHA"
    echo "CODE_ROOT=$_krt_code"
    echo "DESI_ENV=$DESI_ENV_SCRIPT $DESI_ENV_VERSION"
    echo "DESICONDA=${DESICONDA:-}"
    echo "PYTHON=$(command -v python)"
    echo "PYTHONNOUSERSITE=$PYTHONNOUSERSITE"
    echo "PYTHONPATH=${PYTHONPATH:-}"
    echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
    echo "LIBCERF_SHA256=$LIBCERF_SHA256"
    echo "VOIGT_SO_SHA256=$VOIGT_SO_SHA256"
    echo "--- ldd _voigt.so"
    echo "$_krt_ldd"
    echo "--- python check"
    echo "$_krt_py"
} > "$_krt_rec" || _krt_die "cannot write runtime record $_krt_rec"
echo "[runtime-env] OK: kit libcerf mapped, compiled Voigt in use, no home paths; record: $_krt_rec"
unset _krt_had_u _krt_ld _krt_parts _krt_p _krt_cerf _KRT_ALLOW

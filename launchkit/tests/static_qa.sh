#!/usr/bin/env bash
# launchkit/tests/static_qa.sh — CP1b static QA. Login node, read-only.
# Writes no file anywhere, submits nothing (sbatch/squeue are shadowed to fail loudly), and
# checks that no campaign run root appears on PSCRATCH. Reads: this kit, the frozen mirror,
# the shared input trees (listings/stat only) and the preserved Gate-A reference.
set -uo pipefail
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$KIT/pins.env"
export PYTHONDONTWRITEBYTECODE=1
pass=0; fail=0
ok ()  { pass=$((pass+1)); echo "  PASS  $*"; }
bad () { fail=$((fail+1)); echo "  FAIL  $*"; }
chk () { local d="$1" out; shift; if out="$("$@" 2>&1)"; then ok "$d"; else bad "$d"; tail -15 <<< "$out" | sed 's/^/        /'; fi; }
refuses () { local d="$1"; shift; if "$@" >/dev/null 2>&1; then bad "$d (was accepted)"; else ok "$d"; fi; }
sbatch () { echo "QA: sbatch must not be called" >&2; return 99; }; export -f sbatch
squeue () { echo "QA: squeue must not be called" >&2; return 99; }; export -f squeue
ps_runs () { ls /pscratch/sd/j/jibancat | grep -c "^${RUN_PREFIX}" || true; }
desi_py () { bash -c 'set +u; source "$0" "$1" >/dev/null 2>&1; shift; PYTHONNOUSERSITE=1 python "$@"' "$DESI_ENV_SCRIPT" "$DESI_ENV_VERSION" "$@"; }
PS_BEFORE="$(ps_runs)"
DATE=20991231   # placeholder date for dry-runs only

echo "== 1. syntax"
for f in "$KIT"/bin/*.sh "$KIT"/tests/*.sh; do chk "bash -n $(basename "$f")" bash -n "$f"; done
for f in "$KIT"/bin/*.py; do chk "python ast $(basename "$f")" python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$f"; done
command -v shellcheck >/dev/null && chk "shellcheck" shellcheck -S warning "$KIT"/bin/*.sh || echo "  SKIP  shellcheck not installed on this system"

echo "== 2. S1 write guard"
chk "guard cases (tests/test_guard.sh)" bash "$KIT/tests/test_guard.sh"

echo "== 3. pinned bytes"
chk "kit wrapper + libcerf match pins" bash -c "KIT_ROOT='$KIT'; source '$KIT/bin/kit_common.sh'; kit_verify_carried"
chk "wrapper git blob = $WRAPPER_GIT_BLOB (G3)" test "$(git hash-object --no-filters "$KIT/slurm/submit_desi_mock_nersc.hardened.sh")" = "$WRAPPER_GIT_BLOB"
chk "kit libcerf = the 2024-09-28 build it replaces" test "$(sha256sum < /global/homes/j/jibancat/.local/usr/local/lib64/libcerf.so.2.5 | cut -c1-64)" = "$LIBCERF_SHA256"
chk "mirror: checksum-of-checksums, 682 files, pinned artifacts" bash -c "KIT_ROOT='$KIT'; source '$KIT/bin/kit_common.sh'; kit_verify_mirror"
chk "Gate-A reference SHA256SUMS pin + 11 files" bash -c "[ \"\$(sha256sum < '$GATE_A_REFERENCE/SHA256SUMS' | cut -c1-64)\" = '$GATE_A_REFERENCE_SUMS_SHA256' ] && cd '$GATE_A_REFERENCE' && sha256sum -c --quiet SHA256SUMS"
chk "kit files: launchkit/ only, science tree untouched" bash -c "cd '$KIT/..' && [ -z \"\$(git status --porcelain --untracked-files=all | grep -v ' launchkit/')\" ]"

echo "== 4. v3.0.6 config generation (mock-0, matterhorn-124)"
GEN=(python3 "$KIT/bin/make_mock_config.py" --kit-root "$KIT" --run-root "/pscratch/sd/j/jibancat/${RUN_PREFIX}v3.0.6_mock-0_matterhorn-124_$DATE"
     --mock 0 --variant matterhorn-124 --qsocat-name zcat.fits --truth-name hcd_truth_cat.fits)
CFG="$("${GEN[@]}" --out-config - --out-manifest /dev/null 2>/dev/null)"
N_GEN="$(sed -n 's/^OUTER_MAX_INDEX=//p' <<< "$CFG")"
N_FINDER="$(desi_py -c "import sys; sys.path.insert(0, '$MIRROR/source/slurm/nersc/production'); import resume_positions as r; print(len(r.speclist_positions('$V306_ROOT/mock-0/matterhorn-124')))")"
chk "N = $N_GEN equals the finder's own enumeration ($N_FINDER)" test "$N_GEN" = "$N_FINDER"
chk "expected jobs = ceil(N/192) = $(sed -n 's/^KIT_EXPECT_JOBS=//p' <<< "$CFG")" test "$(sed -n 's/^KIT_EXPECT_JOBS=//p' <<< "$CFG")" = "$(( (N_GEN + 191) / 192 ))"
refuses "matterhorn-0 without --null-run is refused" python3 "$KIT/bin/make_mock_config.py" --kit-root "$KIT" --run-root /pscratch/sd/j/jibancat/${RUN_PREFIX}x --mock 0 --variant matterhorn-0 --qsocat-name zcat.fits --truth-name hcd_truth_cat.fits --out-config - --out-manifest -
refuses "a trial window over 4 positions is refused" "${GEN[@]}" --trial 0:5 --out-config - --out-manifest -

echo "== 5. resolved science settings vs the 2LPT-1 baseline (2lpt1_nersc_v1.env at $SCIENCE_SHA)"
RS="$KIT/bin/resolved_settings.sh"; SRC="$MIRROR/source"
BASE="$(bash "$RS" "$SRC/slurm/nersc/production/2lpt1_nersc_v1.env" "$SRC")"
chk "Gate-A config: clean env = baseline ($(wc -l <<< "$BASE") knobs)" test "$(KIT_ROOT=/k KIT_RUN_ROOT=/r KIT_RUN_NAME=n bash "$RS" "$KIT/config/gate_a_v285_mock1.env" "$SRC")" = "$BASE"
chk "v3.0.6 mock-0 config: clean env = baseline" test "$(bash "$RS" <(printf '%s\n' "$CFG") "$SRC")" = "$BASE"
chk "v3.0.6 mock-0 config: inherited env = baseline" test "$(bash "$RS" --inherit <(printf '%s\n' "$CFG") "$SRC")" = "$BASE"
chk "an exported science variable is detected (K=29 in the submit shell)" test "$(K=29 bash "$RS" --inherit <(printf '%s\n' "$CFG") "$SRC")" != "$BASE"

echo "== 6. stage_and_launch.sh: dry-runs and refusals (nothing written, nothing submitted)"
chk "Gate A dry-run" bash "$KIT/bin/stage_and_launch.sh" --gate-a --date $DATE --dry-run
SL=(bash "$KIT/bin/stage_and_launch.sh" --campaign --mock 0 --variant matterhorn-124 --qsocat-name zcat.fits --truth-name hcd_truth_cat.fits --date $DATE)
chk "campaign mock-0 full dry-run" "${SL[@]}" --dry-run
chk "campaign mock-0 trial [174,176) dry-run" "${SL[@]}" --trial 174:176 --dry-run
refuses "--stage-only from a draft kit is refused" "${SL[@]}" --stage-only
refuses "--submit from a draft kit is refused" "${SL[@]}" --submit --authorized-node-hours 100
refuses "PYTHONPATH other than pymon is refused" env PYTHONPATH=/global/homes/j/jibancat/x "${SL[@]}" --dry-run
refuses "an active conda env is refused" env CONDA_PREFIX=/x "${SL[@]}" --dry-run
refuses "a preloaded DESI env is refused" env DESICONDA=/x "${SL[@]}" --dry-run
refuses "an exported science default is refused (K=29; the chain only defaults K)" env K=29 "${SL[@]}" --dry-run
refuses "missing science choices are refused" bash "$KIT/bin/stage_and_launch.sh" --campaign --mock 0 --variant matterhorn-124 --date $DATE --dry-run
refuses "a missing --date is refused" bash "$KIT/bin/stage_and_launch.sh" --gate-a --dry-run

echo "== 7. runtime environment (login-node advisory; authoritative check is in the job)"
refuses "enforce mode refuses outside a Slurm job" env -u SLURM_JOB_ID bash -c "KIT_ROOT='$KIT' KIT_CODE_ROOT='$MIRROR/source' KIT_RUNTIME_RECORD=/dev/null source '$KIT/bin/runtime_env.sh'"
chk "advisory: home LD path stripped, kit libcerf mapped, compiled Voigt, no home paths" \
    bash -c "KIT_RUNTIME_MODE=advisory KIT_ROOT='$KIT' KIT_CODE_ROOT='$MIRROR/source' KIT_RUNTIME_RECORD=/dev/stdout source '$KIT/bin/runtime_env.sh' | tee /dev/stderr | grep -q '^RUNTIME_CHECK PASS'"

echo "== 8. Gate-A comparator self-test (reference vs itself; data checks only)"
chk "gate_a_compare.py --self-test" desi_py -I "$KIT/bin/gate_a_compare.py" --self-test --kit-root "$KIT" --out -

echo "== 9. kit.2: absentee gate and downstream-only recovery (read-only)"
chk "absentee gate: explicit empty-pixel acceptance/rejection (tests/test_absentee_gate.sh)" bash "$KIT/tests/test_absentee_gate.sh"
chk "downstream: no fixed missing-position limit; absentee gate wired in" \
    bash -c "! grep -qE 'N_NOT_DONE\" -(gt|ge|lt|le|eq)' '$KIT/bin/downstream_batch.sh' && grep -q 'bin/absentee_gate.py' '$KIT/bin/downstream_batch.sh'"
RD=(bash "$KIT/bin/recover_downstream.sh")
refuses "recovery: a Gate-A run root is refused" "${RD[@]}" --run "/pscratch/sd/j/jibancat/${RUN_PREFIX}gateA_v2.8.5_mock-1_20261203"
refuses "recovery: a trial run root is refused" "${RD[@]}" --run "/pscratch/sd/j/jibancat/${RUN_PREFIX}v3.0.6_mock-0_matterhorn-124_20261204_trial"
refuses "recovery: a missing run root is refused" "${RD[@]}" --run "/pscratch/sd/j/jibancat/${RUN_PREFIX}v3.0.6_mock-9_matterhorn-124_$DATE"
refuses "recovery: a protected historical root is refused" "${RD[@]}" --run /pscratch/sd/j/jibancat/nersc_prod_2lpt200_v1_20260908
refuses "recovery: a run whose downstream COMPLETED 0:0 is refused (CP4 mock-0)" "${RD[@]}" --run "/pscratch/sd/j/jibancat/${RUN_PREFIX}v3.0.6_mock-0_matterhorn-124_20261204"
refuses "recovery: --submit from a draft kit is refused" "${RD[@]}" --run "/pscratch/sd/j/jibancat/${RUN_PREFIX}v3.0.6_mock-1_matterhorn-124_20261205" --submit --authorized-node-hours 1

echo "== 10. nothing written"
chk "no ${RUN_PREFIX}* root appeared on PSCRATCH (before $PS_BEFORE, after $(ps_runs))" test "$(ps_runs)" = "$PS_BEFORE"

echo "static QA: $pass passed, $fail failed"
[ "$fail" -eq 0 ]

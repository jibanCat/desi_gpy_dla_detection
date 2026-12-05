#!/usr/bin/env bash
# launchkit/tests/test_absentee_gate.sh — explicit empty-pixel acceptance/rejection test for the kit.2
# absentee gate (PI ruling 3(a), CP5, 2026-12-05). Login node, read-only: the real v3.0.6 inputs and
# the frozen mirror's source tree are read; the not-done lists are passed in memory. Writes nothing.
#
# Accept: positions whose pixel has zero quasars in the finder's selection, in any number.
# Reject: any absent position whose pixel has >= 1 selected quasar (including exactly one), and any
#         malformed list. The cases are the real CP5 absentees plus their nearest non-empty neighbours.
set -uo pipefail
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$KIT/pins.env"
export PYTHONDONTWRITEBYTECODE=1
pass=0; fail=0
desi_py () { bash -c 'set +u; source "$0" "$1" >/dev/null 2>&1; shift; PYTHONNOUSERSITE=1 python "$@"' "$DESI_ENV_SCRIPT" "$DESI_ENV_VERSION" "$@"; }
res () { if [ "$1" = ok ]; then pass=$((pass+1)); echo "  PASS  $2"; else fail=$((fail+1)); echo "  FAIL  $2"; fi; }

# g <expected exit> <description> <mock N> <required output regex> [positions...]
g () {
    local exp="$1" desc="$2" m="$3" want="$4"; shift 4
    local md="$V306_ROOT/mock-$m/matterhorn-124" out rc
    out="$(desi_py -I "$KIT/bin/absentee_gate.py" --code "$MIRROR/source" --mockdir "$md" --qsocat "$md/zcat.fits" \
           --not-done <(printf '%s\n' "$@") 2>&1)"; rc=$?
    if [ "$rc" = "$exp" ] && grep -qE "$want" <<< "$out"; then res ok "$desc (exit $rc)"; else res bad "$desc (exit $rc, expected $exp; want /$want/)"; fi
    sed 's/^/        /' <<< "$out"
}

echo "-- decision rule (synthetic arrays)"
out="$(desi_py -I "$KIT/bin/absentee_gate.py" --self-test 2>&1)"; rc=$?
sed 's/^/        /' <<< "$out"
[ "$rc" = 0 ] && grep -q '^SELF_TEST PASS' <<< "$out" && res ok "self-test: strict 2.0<z<4.25, TARGETID-in-fibermap selection" || res bad "self-test"

echo "-- acceptance: absent positions whose pixel has zero selected quasars"
g 0 "mock-1 positions 615, 968 (healpix 1043, 1667: the CP5 failure) are accepted" 1 \
  '^ABSENTEE_GATE PASS positions=1265 absent=2 explained=2' 615 968
g 0 "mock-2 positions 621, 1166 (healpix 1051, 2167) are accepted" 2 '^ABSENTEE_GATE PASS positions=1264 absent=2 explained=2' 621 1166
g 0 "mock-0 position 615 (healpix 1043, the CP4 absentee) is accepted" 0 '^ABSENTEE_GATE PASS positions=1264 absent=1 explained=1' 615
g 0 "no absent position is accepted" 1 '^ABSENTEE_GATE PASS positions=1265 absent=0'

echo "-- rejection: an absent position whose pixel has selected quasars"
g 1 "mock-1 position 584 (healpix 930, exactly 1 selected quasar) is rejected" 1 \
  'position=584 healpix=930 .*selected_2<z<4.25=1 -> NOT EXPLAINED' 584
g 1 "mock-1 position 621 (healpix 1051: 1 selected quasar in mock-1, 0 in mock-2) is rejected" 1 \
  'position=621 healpix=1051 .*=1 -> NOT EXPLAINED' 621
g 1 "mock-1 615, 968 plus 614 (healpix 1041, 36 selected) is rejected: one unexplained absentee fails the run" 1 \
  '^ABSENTEE_GATE FAIL positions=1265 absent=3 explained=2 .*not_explained=614:1041:36' 615 968 614

echo "-- rejection: malformed not-done lists (a refusal, never a pass)"
g 2 "a position outside [0, N) is refused" 1 '^ABSENTEE_GATE ERROR .*outside' 1265
g 2 "a non-integer line is refused" 1 '^ABSENTEE_GATE ERROR .*not a position index' x
g 2 "a repeated position is refused" 1 '^ABSENTEE_GATE ERROR .*repeated' 615 615

echo "absentee gate tests: $pass passed, $fail failed"
[ "$fail" -eq 0 ]

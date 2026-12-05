#!/usr/bin/env bash
# launchkit/tests/test_guard.sh — S1 write-guard cases. Pure path evaluation: writes nothing.
set -uo pipefail
KIT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$KIT_ROOT/pins.env"
source "$KIT_ROOT/bin/kit_guard.sh"
F="$CAMPAIGN_CFS_ROOT"; PS=/pscratch/sd/j/jibancat
V306="$V306_ROOT/mock-0/matterhorn-124"
pass=0; fail=0
t () {  # t <expect ok|refuse> <purpose> <path>
    if kit_guard "$2" "$3" 2>/dev/null; then got=ok; else got=refuse; fi
    if [ "$got" = "$1" ]; then pass=$((pass+1)); else fail=$((fail+1)); echo "  FAIL: expected $1, got $got: [$2] $3"; fi
}
[ "$(id -un)" = "$CAMPAIGN_OWNER" ] || { echo "run as $CAMPAIGN_OWNER"; exit 2; }

# shared inputs (every purpose), canonical and alias spellings
for pur in run deliver install; do
    t refuse $pur "$V306/outputs"
    t refuse $pur "/global/cfs/projectdirs/desi/mocks/lya_forest/develop/lyacolore_2lpt/qq_desi_y5/v3.0.6/mock-0/x"
    t refuse $pur "/global/cfs/cdirs/desi/mocks/lya_forest/develop/lyacolore_2lpt/qq_desi_y5/v3.0.6/x"
    t refuse $pur "$GATE_A_MOCKDIR/x"
    t refuse $pur "/global/cfs/cdirs/desicollab/science/lya/mock_analysis/develop/lyacolore_2lpt/x"
done
# frozen mirror, existing DLA/2lpt (incl. 2LPT-200), preserved reference, historical PSCRATCH roots
for pur in run deliver install; do
    t refuse $pur "$MIRROR/x"
    t refuse $pur "/global/cfs/cdirs/desicollab/users/jibancat/DLA/2lpt/mock-200/2lpt200_loa124_v1/x"
    t refuse $pur "/global/cfs/cdirs/desicollab/users/jibancat/DLA/2lpt/new_sibling"
    t refuse $pur "/global/cfs/projectdirs/desi/users/jibancat/DLA/2lpt/mock-0/x"
    t refuse $pur "$F/references/pilotM_mock-1_v2.8.5_20260907/x"
    t refuse $pur "$PS/nersc_prod_2lpt200_v1_20260908"
    t refuse $pur "$PS/nersc_prod_2lpt200_v1_20260908/code"
    t refuse $pur "$PS/pilot_mirror_2lpt1_891db99_20260907/outputs"
    t refuse $pur "$PS/pilot_mock200_2lpt200_891db99_20260907"
    t refuse $pur "$PS/finder-2lpt-v1_x/../nersc_prod_2lpt200_v1_20260908/outputs"
done
# run: only <own scratch>/finder-2lpt-v1_<name>
t ok     run "$PS/finder-2lpt-v1_gateA_v2.8.5_mock-1_20261210"
t ok     run "$PS/finder-2lpt-v1_v3.0.6_mock-0_matterhorn-124_20261210/outputs/logs"
t refuse run "$PS"
t refuse run "$PS/other_dir"
t refuse run "$PS/finder-2lpt-v1_"
t refuse run "/pscratch/sd/x/xyz/finder-2lpt-v1_foo"
t refuse run "/global/homes/j/jibancat/finder-2lpt-v1_x"
t refuse run "$F/production/x"
t refuse run "relative/finder-2lpt-v1_x"
t refuse run ""
# deliver: campaign production/ and validation/ only
t ok     deliver "$F/production/qq_desi_y5_v3.0.6/mock-0/matterhorn-124/finder-2lpt-v1_v3.0.6_mock-0_matterhorn-124_20261210"
t ok     deliver "$F/validation/gate-a/finder-2lpt-v1_gateA_v2.8.5_mock-1_20261210"
t ok     deliver "/global/cfs/cdirs/desi/users/jibancat/DLA/finder-2lpt-v1/production/x"
t refuse deliver "$F/production"
t refuse deliver "$F/launchkits/kit-0123456789ab"
t refuse deliver "$F/control/CONTROL_BOARD.md"
t refuse deliver "$F/x"
t refuse deliver "/global/cfs/cdirs/desicollab/users/jibancat/DLA/x"
t refuse deliver "/global/cfs/cdirs/desicollab/users/someoneelse/x"
t refuse deliver "$PS/finder-2lpt-v1_x"
# install: launchkits/kit-<sha12> only
t ok     install "$F/launchkits/kit-0123456789ab"
t refuse install "$F/launchkits/kit-0123"
# a qualified-kit link name is never an install target: refused by the pattern while it does not exist
# (kit.2 note: kit_canon resolves an EXISTING link to its kit-<sha12> folder, which kit_guard_fresh refuses below)
t refuse install "$F/launchkits/finder-2lpt-v1-kit.9"
t refuse install "$F/production/x"
# fresh
if kit_guard_fresh "$F/references" 2>/dev/null; then fail=$((fail+1)); echo "  FAIL: fresh accepted an existing path"; else pass=$((pass+1)); fi
if kit_guard_fresh "$PS/finder-2lpt-v1_does_not_exist_qa" 2>/dev/null; then pass=$((pass+1)); else fail=$((fail+1)); echo "  FAIL: fresh refused a new path"; fi
if [ -L "$F/launchkits/finder-2lpt-v1-kit.1" ]; then
    if kit_guard_fresh "$F/launchkits/finder-2lpt-v1-kit.1" 2>/dev/null; then fail=$((fail+1)); echo "  FAIL: fresh accepted the existing kit.1 link"; else pass=$((pass+1)); fi
fi

echo "guard tests: $pass passed, $fail failed"
[ "$fail" -eq 0 ]

#!/usr/bin/env bash
# launchkit/bin/install_kit.sh — CP2 ONLY (needs the CP2 approval). Installs launchkit/ from
# commit K to $CAMPAIGN_CFS_ROOT/launchkits/kit-<sha12>/, read-only, with an install manifest.
#
#   bash launchkit/bin/install_kit.sh <full 40-hex commit K>      # from the HOME worktree, login node
#
# Refuses unless K is a full commit that descends from the science SHA and whose diff against it
# touches launchkit/ only (G2), and whose wrapper blob is the pinned one (G3). Writes nothing
# but the new kit folder. Never re-installs over an existing folder; never edits one in place.
set -euo pipefail
KIT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
# shellcheck source=kit_common.sh
source "$KIT_ROOT/bin/kit_common.sh"
K="${1:?usage: install_kit.sh <full commit sha>}"
GIT=(git -C "$KIT_ROOT")

[[ "$K" =~ ^[0-9a-f]{40}$ ]] || kit_die "give the full 40-hex commit"
[ "$("${GIT[@]}" rev-parse --verify "$K^{commit}")" = "$K" ] || kit_die "$K is not a commit"
"${GIT[@]}" merge-base --is-ancestor "$SCIENCE_SHA" "$K" || kit_die "$K does not descend from $SCIENCE_SHA (G2)"
OUTSIDE="$("${GIT[@]}" diff --name-only "$SCIENCE_SHA" "$K" | grep -v '^launchkit/' || true)"
[ -z "$OUTSIDE" ] || kit_die "K changes files outside launchkit/: $OUTSIDE"
[ "$("${GIT[@]}" rev-parse "$K:launchkit/slurm/submit_desi_mock_nersc.hardened.sh")" = "$WRAPPER_GIT_BLOB" ] \
    || kit_die "wrapper blob in K is not $WRAPPER_GIT_BLOB (G3)"

DEST="$CAMPAIGN_CFS_ROOT/launchkits/kit-${K:0:12}"
kit_guard install "$DEST" || kit_die "install path refused by the write guard"
kit_guard_fresh "$DEST" || kit_die "$DEST exists; a kit folder is installed once"
( umask 0027; mkdir -p "$DEST" )
# Archive from the repo top: run from a subdirectory, git archive restricts to that subdirectory.
TOP="$("${GIT[@]}" rev-parse --show-toplevel)"
git -C "$TOP" archive --format=tar "$K:launchkit" | tar -x -C "$DEST"
[ "$(git -C "$TOP" ls-tree -r --name-only "$K:launchkit" | LC_ALL=C sort)" \
  = "$(cd "$DEST" && find . ! -type d -printf '%P\n' | LC_ALL=C sort)" ] \
    || kit_die "extracted files differ from $K:launchkit; $DEST is incomplete, do not use it"
echo "$K" > "$DEST/KIT_COMMIT"
( cd "$DEST" && find . -type f ! -name INSTALL_MANIFEST.sha256 -printf '%P\n' | LC_ALL=C sort \
      | xargs -d '\n' sha256sum > INSTALL_MANIFEST.sha256 )
chmod -R a-w "$DEST"
( cd "$DEST" && sha256sum -c --quiet INSTALL_MANIFEST.sha256 ) || kit_die "post-install verification failed"
kit_log "installed $K -> $DEST"
kit_log "INSTALL_SHA256=$(kit_sha "$DEST/INSTALL_MANIFEST.sha256")  (record on the control board)"
kit_log "read-only self-check:"
bash "$DEST/bin/stage_and_launch.sh" --gate-a --date "$(date +%Y%m%d)" --dry-run

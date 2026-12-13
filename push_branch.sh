#!/usr/bin/env bash
# Push ~/pipeline-backup (the in-use code + README.md, ENVIRONMENT.md, requirements.txt) to a BRANCH of
# the configured upstream repository - never to main (main = ../rover1_pipeline/update_and_push.sh).
#
#   ./push_branch.sh [branch] "what changed"      refresh, show the changes, ask, commit, push (branch default: pipeline-backup)
#   ./push_branch.sh -y [branch] "what changed"   the same without the question
#   ./push_branch.sh --dry-run [branch]           only show what would be refreshed / committed; nothing is written
#
# 1. Refresh: every file here that mirrors the live code is copied again from ~/teleops (the same path) or, for
#    rover_tools/, from ~/podman_rover; files listed in .backup-extra (teleops paths, one per line) are added. This
#    folder's own files (README.md, ENVIRONMENT.md, requirements.txt, .gitignore, this script, .backup-extra) are kept.
# 2. Commit + push: a new branch starts on its own (its first commit has no parent: this layout is not main's); an
#    existing one gets a commit on top of its tip on GitHub. The git data lives in ~/.pipeline-backup.git, so this
#    folder stays a plain folder and ~/rover1_pipeline (main) is never touched. The GitHub identity and login are
#    taken from ~/rover1_pipeline's own git config (user, gh auth git-credential), as update_and_push.sh uses them.
set -euo pipefail

DST="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"     # this folder: ~/pipeline-backup
TELEOPS="${TELEOPS_DIR:-$HOME/teleops}"
PODMAN="${PODMAN_DIR:-$HOME/podman_rover}"
MAIN_REPO="$HOME/rover1_pipeline"                         # its config: the remote, the user, the GitHub login
GD="$HOME/.pipeline-backup.git"                           # this script's git data (outside the folder)
OWN=(README.md ENVIRONMENT.md requirements.txt .gitignore push_branch.sh .backup-extra)
MAX_MB=20                                                 # refuse any file bigger than this

YES=0 DRY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        -y|--yes) YES=1; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n 2,7p "$0"; exit 0 ;;
        -*) echo "STOP: unknown option $1 (see --help)" >&2; exit 2 ;;
        *) break ;;
    esac
done
BRANCH="${1:-pipeline-backup}"
MSG="${2:-}"
case "$BRANCH" in
    main|master) echo "STOP: not $BRANCH - main is pushed by ~/rover1_pipeline/update_and_push.sh" >&2; exit 2 ;;
esac
git check-ref-format --branch "$BRANCH" >/dev/null 2>&1 || { echo "STOP: '$BRANCH' is not a valid branch name" >&2; exit 2; }
for d in "$TELEOPS" "$PODMAN" "$MAIN_REPO/.git"; do
    [[ -e "$d" ]] || { echo "STOP: $d not found" >&2; exit 2; }
done
URL="$(git -C "$MAIN_REPO" remote get-url origin)"

# ---- 1. refresh from the live code ----------------------------------------------------------------------------
live_of() {   # a path in this folder -> the live file it mirrors
    case "$1" in rover_tools/*) echo "$PODMAN/${1#rover_tools/}" ;; *) echo "$TELEOPS/$1" ;; esac
}
is_own() { local o; for o in "${OWN[@]}"; do [[ "$1" == "$o" ]] && return 0; done; return 1; }

mapfile -t FILES < <(cd "$DST" && find . -path '*/__pycache__' -prune -o -type f -print | sed 's|^\./||' | sort)
if [[ -f "$DST/.backup-extra" ]]; then
    while read -r f; do
        f="${f%%#*}"; f="${f//[[:space:]]/}"
        [[ -n "$f" ]] && FILES+=("$f")
    done < "$DST/.backup-extra"
fi
changed=0 added=0 gone=()
declare -A seen=()
for f in "${FILES[@]}"; do
    [[ -n "${seen[$f]:-}" ]] && continue
    seen[$f]=1
    is_own "$f" && continue
    src="$(live_of "$f")"
    if [[ ! -f "$src" ]]; then
        gone+=("$f"); continue
    fi
    if [[ ! -f "$DST/$f" ]]; then
        echo "  new      $f"; added=$((added + 1))
    elif ! cmp -s "$src" "$DST/$f"; then
        echo "  changed  $f"; changed=$((changed + 1))
    else
        continue
    fi
    if (( ! DRY )); then
        mkdir -p "$(dirname "$DST/$f")"
        cp -p "$src" "$DST/$f"
    fi
done
for f in "${gone[@]}"; do echo "  !! $f: not in the live code any more (kept here)"; done
echo "Refresh from ~/teleops + ~/podman_rover: $changed changed, $added new$( (( DRY )) && echo " (dry run: nothing copied)")"

big=$(cd "$DST" && find . -path '*/__pycache__' -prune -o -type f -size +"${MAX_MB}"M -print)
if [[ -n "$big" ]]; then
    echo "STOP: files over ${MAX_MB} MB here (weights / recordings?):" >&2
    echo "$big" >&2
    exit 2
fi

# ---- 2. commit + push to the branch ----------------------------------------------------------------------------
# (asked through ~/rover1_pipeline: its GitHub login. exit 2 = no such branch; anything else = GitHub not reached)
rc=0; git -C "$MAIN_REPO" ls-remote --exit-code --heads origin "$BRANCH" >/dev/null 2>&1 || rc=$?
case $rc in
    0) EXISTS=1 ;;
    2) EXISTS=0 ;;
    *) echo "STOP: GitHub not reached (git ls-remote exit $rc) - network / login?" >&2; exit 2 ;;
esac
if (( DRY )); then
    echo "Branch $BRANCH: $( (( EXISTS )) && echo "exists on GitHub - a commit on top of it" || echo "new - its first commit, on its own (not on main)")"
    echo "Dry run: nothing committed or pushed."
    exit 0
fi

g() { git --git-dir="$GD" --work-tree="$DST" "$@"; }
if [[ ! -d "$GD" ]]; then
    git --git-dir="$GD" --work-tree="$DST" init --quiet
fi
g config core.bare false
g remote get-url origin >/dev/null 2>&1 && g remote set-url origin "$URL" || g remote add origin "$URL"
for k in user.name user.email; do                          # the same identity as main's pushes
    v="$(git -C "$MAIN_REPO" config --get "$k" || true)"
    [[ -n "$v" ]] && g config "$k" "$v"
done
g config --unset-all credential.https://github.com.helper 2>/dev/null || true
while IFS= read -r v; do                                   # the same GitHub login (gh auth git-credential)
    g config --add credential.https://github.com.helper "$v"
done < <(git -C "$MAIN_REPO" config --get-all credential.https://github.com.helper || true)

g symbolic-ref HEAD "refs/heads/$BRANCH"
if (( EXISTS )); then
    g fetch --quiet origin "+refs/heads/$BRANCH:refs/remotes/origin/$BRANCH"
    g update-ref "refs/heads/$BRANCH" "refs/remotes/origin/$BRANCH"
    g reset --quiet                                        # the index = the branch on GitHub; the files stay as they are
else
    g update-ref -d "refs/heads/$BRANCH" 2>/dev/null || true
    g read-tree --empty                                    # a new branch: its first commit has no parent
fi
g add -A
if g diff --cached --quiet; then
    echo "Nothing changed on $BRANCH - nothing to push."
    exit 0
fi
echo "Changes for branch $BRANCH$( (( EXISTS )) || echo " (new)"):"
g diff --cached --stat | tail -n 40

if (( ! YES )); then
    read -r -p "Commit and push these to $BRANCH? [y/N] " a
    [[ "$a" == [yY]* ]] || { g reset --quiet 2>/dev/null || g read-tree --empty; echo "Not pushed (the files are refreshed, nothing committed)."; exit 1; }
fi
[[ -n "$MSG" ]] || MSG="pipeline-backup from rover1 $(date '+%Y-%m-%d %H:%M')"
g commit --quiet -m "$MSG"
g push --quiet -u origin "$BRANCH"
echo "Pushed to $BRANCH: $(g log -1 --format='%h %s')"
echo "  https://github.com/$(sed -E 's#^(https://github.com/|git@github.com:)##; s#\.git$##' <<<"$URL")/tree/$BRANCH"

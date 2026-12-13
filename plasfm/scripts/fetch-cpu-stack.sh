#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    printf 'Usage: bash %s <new-source-directory>\n' "$0" >&2
    exit 2
fi

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source_root=$1
mkdir -- "$source_root"
while read -r repo revision; do
    [[ -n $repo && $repo != \#* ]] || continue
    git init --quiet "$source_root/$repo"
    git -C "$source_root/$repo" fetch --quiet --depth=1 "https://github.com/guderianXu/$repo.git" "$revision"
    git -C "$source_root/$repo" checkout --quiet --detach FETCH_HEAD
done < "$repo_root/cpu-stack.lock"

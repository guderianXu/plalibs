#!/usr/bin/env bash
# Optional Linux evidence run. Give only the built CLI, its runtime libraries
# and six PNGs to the process. The destination must be empty and is writeable.
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: bash $0 /path/to/plasfm_photos EMPTY_OUTPUT_DIRECTORY" >&2
    exit 2
fi
executable=$(realpath "$1")
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
mkdir -p -- "$2"
output=$(realpath "$2")
if [[ ! -x "$executable" || -n "$(find "$output" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Supply the built executable and an empty output directory" >&2
    exit 2
fi

# Read dynamic paths from this trusted, locally built executable. No host
# source, user home, package prefix, /mnt or reference directory is mounted.
libraries=$(LC_ALL=C ldd "$executable")
if grep -q 'not found' <<< "$libraries"; then
    echo "$libraries" >&2
    exit 1
fi
mounts=(--ro-bind "$executable" /bin/plasfm_photos --bind "$output" /output)
while read -r library; do
    mounts+=(--ro-bind "$library" "$library")
done < <(awk '$2 == "=>" && $3 ~ /^\// {print $3} $1 ~ /^\// {print $1}' <<< "$libraries")
photos=()
for index in {0..5}; do
    filename="camera_0$index.png"
    # The isolated process cannot infer a calibration or view from a fixture name.
    alias="/input/frame-$index.png"
    mounts+=(--ro-bind "$root/tests/data/six_photos/images/$filename" "$alias")
    photos+=("$alias")
done
exec bwrap --unshare-all --die-with-parent --new-session --clearenv --setenv OMP_NUM_THREADS 1 \
    --proc /proc --dev /dev --tmpfs /tmp "${mounts[@]}" --chdir /input \
    /bin/plasfm_photos --output /output "${photos[@]}"

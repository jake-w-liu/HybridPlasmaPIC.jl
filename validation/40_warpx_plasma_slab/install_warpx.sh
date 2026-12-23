#!/usr/bin/env bash
# Install the WarpX of case 40 for Linux on x86-64 into a new directory.
#
#   install_warpx.sh install DIRECTORY   the packages of environment.lock, each with its checksum
#   install_warpx.sh solve DIRECTORY     the newest packages that fit WARPX, and a new lock for them
set -euo pipefail

MAMBA_URL=https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-1/micromamba-linux-64
MAMBA_SHA256=73ffc9f5294c552c6abf3c647a014e3076a19e6dccd01286302e923a1cba9d1d
WARPX=warpx=26.12=np2py312hd2f9d86_0

mode=$1 prefix=$2
lock=$(cd "$(dirname "$0")" && pwd)/environment.lock
[[ ! -e $prefix ]] || { echo "$prefix exists already" >&2; exit 1; }
work=$(mktemp -d)
curl -fsSL --retry 3 -o "$work/micromamba" "$MAMBA_URL"
echo "$MAMBA_SHA256  $work/micromamba" | sha256sum --check
chmod +x "$work/micromamba"
export MAMBA_ROOT_PREFIX=$work/root

case $mode in
install)
    # Lines of the lock: the checksum and the address of one package.
    mkdir "$work/packages"
    awk '{print $2}' "$lock" | (cd "$work/packages" && xargs -n 1 -P 8 curl -fsSL --retry 3 -O)
    awk '{n = split($2, part, "/"); print $1 "  " part[n]}' "$lock" |
        (cd "$work/packages" && sha256sum --check --quiet)
    echo @EXPLICIT >"$work/explicit.txt"
    awk -v root="$work/packages" '{n = split($2, part, "/"); print root "/" part[n]}' "$lock" \
        >>"$work/explicit.txt"
    "$work/micromamba" create -y -p "$prefix" -f "$work/explicit.txt"
    ;;
solve)
    "$work/micromamba" create -y -p "$prefix" --override-channels -c conda-forge "$WARPX"
    "$prefix/bin/python" -I - "$prefix/conda-meta" >"$lock" <<'PYTHON'
import json
import pathlib
import sys

for path in sorted(pathlib.Path(sys.argv[1]).glob("*.json")):
    package = json.loads(path.read_text())
    print(package['sha256'], '', package['url'])
PYTHON
    ;;
*)
    echo "unknown mode $mode" >&2
    exit 1
    ;;
esac
wc -l "$lock"

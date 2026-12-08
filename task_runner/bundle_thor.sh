#!/usr/bin/env bash
# Assemble a task bundle from the existing Thor installation.
set -euo pipefail
umask 077

if (( $# != 3 )); then
    printf '%s\n' 'Usage: bundle_thor.sh EXISTING_ROOT SOURCE_CORPUS OUTPUT_DIRECTORY' >&2
    exit 2
fi
old_root=$(realpath -e -- "$1")
corpus=$(realpath -e -- "$2")
out=$(realpath -m -- "$3")
assets=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
recipe="$assets/recipe"
commit=b5b372ab9e065caf8b4f5ee14436b59ca3f28766
[[ $(uname -sm) == "Linux aarch64" ]]
[[ $(git -C "$old_root/espnet" rev-parse HEAD) == "$commit" ]]
git -C "$old_root/espnet" diff --quiet HEAD -- espnet2 egs2/jsut/tts1
[[ -f "$corpus/transcript_utf8.txt" && -d "$corpus/wav" ]]
[[ -d "$old_root/cache/nltk_data" ]]
[[ -x "$assets/tts-runner" && -f "$recipe/pipeline.py" ]]

mkdir -- "$out"
runtime="$out/runtime"
mkdir -p "$runtime/bin" "$runtime/lib" "$out/input/jingshanghe" "$out/cache"
cp -p "$assets/tts-runner" "$assets/start.py" "$out/"
cp -a "$assets"/{Cargo.toml,Cargo.lock,src,tests,bundle_thor.sh,verify_bundle.py,README.md} "$out/"
cp -a "$recipe" "$out/recipe"
printf '%s\n' 'Copying Python, native extensions, and CUDA user libraries.'
cp -Lp "$old_root/.venv/bin/python" "$runtime/bin/python3.12"
cp -p "$(command -v git)" "$runtime/bin/git"
cp -aL --reflink=auto /usr/lib/python3.12 "$runtime/lib/"
site="$runtime/lib/python3.12/dist-packages"
mkdir -p "$site"
cp -a --reflink=auto "$old_root/.venv/lib/python3.12/site-packages/." "$site/"
for editable in "$site"/__editable__.espnet-*.pth; do
    test -f "$editable"
    printf '%s\n' '../../../../espnet' > "$editable"
done
for record in "$site"/espnet-*.dist-info/direct_url.json; do
    if [[ -f "$record" ]]; then
        printf '%s\n' '{"vcs_info":{"vcs":"git","commit_id":"b5b372ab9e065caf8b4f5ee14436b59ca3f28766"},"url":"https://github.com/espnet/espnet.git"}' > "$record"
    fi
done
cp -a --reflink=auto "$old_root/cache/nltk_data" "$out/cache/"
chmod -R go-w "$out/cache/nltk_data"

printf '%s\n' 'Copying ESPnet and the VITS alignment extension.'
git clone --quiet --no-hardlinks --no-local --no-checkout "$old_root/espnet" "$out/espnet"
git -C "$out/espnet" checkout --quiet --detach "$commit"
git -C "$out/espnet" remote remove origin
align=espnet2/gan_tts/vits/monotonic_align
cp -p "$old_root/espnet/$align"/core*.so "$out/espnet/$align/"
printf '%s\n' 'Copying the Jingshanghe corpus.'
cp -a --reflink=auto "$corpus/transcript_utf8.txt" "$corpus/wav" "$out/input/jingshanghe/"

# Bundle linked user-space libraries resolved from the system. The target supplies
# the Linux loader, glibc and the NVIDIA driver libraries that match its kernel.
printf '%s\n' 'Collecting native shared libraries.'
python3 - "$out" <<'PY'
from pathlib import Path
import re
import shutil
import subprocess
import sys

root = Path(sys.argv[1])
runtime = root / "runtime"
system_roots = ("/lib/", "/lib64/", "/usr/lib/", "/usr/lib64/")
system_only = re.compile(
    r"^(ld-linux.*|lib(c|m|pthread|dl|rt|util|resolv|anl|nss_[^.]+)\.so\..*"
    r"|libcuda\.so.*|libnvidia.*|libnvcuvid.*|libnvrm.*|libnvsci.*|libnvhost.*)$"
)
paths = list((runtime / "bin").iterdir())
paths += [p for p in (runtime / "lib").rglob("*.so*") if p.is_file()]
paths += list((root / "espnet/espnet2/gan_tts/vits/monotonic_align").glob("core*.so"))
for path in paths:
    with path.open("rb") as handle:
        if handle.read(4) != b"\x7fELF":
            continue
    output = subprocess.run(["ldd", str(path)], text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL).stdout
    for soname, resolved in re.findall(r"^\s*(\S+) => (/\S+)", output, re.M):
        if resolved.startswith(system_roots) and not system_only.fullmatch(soname):
            dest = runtime / "lib" / soname
            if not dest.exists():
                shutil.copy2(resolved, dest)
PY
printf '%s\n' 'Bundle prepared.'

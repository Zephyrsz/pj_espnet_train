#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "$(uname -s)-$(uname -m)" != Darwin-arm64 || $# != 1 ]]; then
    echo "Usage on Apple Silicon: bash portable_tts/build_macos.sh OUTPUT_DIR" >&2
    exit 2
fi
out="$1"
if [[ -e "$out" ]]; then
    echo "Output already exists: $out" >&2
    exit 2
fi
sdk=.runtime/portable-sdk
deps=.runtime/portable-deps
ort=1.24.4
jt=0.4.1
cdn="https://cdn.jsdelivr.net/gh/microsoft/onnxruntime@v$ort"
jt_src="$sdk/pyopenjtalk-$jt/lib/open_jtalk/src"
ort_lib="$deps/onnxruntime/capi/libonnxruntime.$ort.dylib"
mkdir -p "$sdk/notices" "$(dirname "$out")"

download() {
    local url="$1" file="$2" checksum="$3" part="$2.part"
    if [[ ! -f "$file" ]]; then
        curl -fsSL --retry 2 --max-time 60 "$url" -o "$part"
        printf '%s  %s\n' "$checksum" "$part" | shasum -a 256 -c - >/dev/null
        mv "$part" "$file"
    fi
    printf '%s  %s\n' "$checksum" "$file" | shasum -a 256 -c - >/dev/null
}
while read -r checksum header; do
    download "$cdn/include/onnxruntime/core/session/$header" "$sdk/$header" "$checksum"
done <<'HEADERS'
9ed0d7054a4e74249467365b25b415d36f51a44a6349e2a994a1812e4723d1e2 onnxruntime_c_api.h
5eb8809db561261210ffcafcf9823873f0603fd799542797b6b728bb3f75e5f6 onnxruntime_cxx_api.h
022f4559009a35b157bc05a1aae9a59a2603a17e535d9410a49d0f9187f18039 onnxruntime_cxx_inline.h
e94ac3490697bdb107844fa9d403952ee7136134132a057eae5c1207b57ce352 onnxruntime_ep_c_api.h
88b242845d25981633a0bbd1c148e273cf8bfb016ea3f57c4af41a06530f72b0 onnxruntime_float16.h
HEADERS

download "https://files.pythonhosted.org/packages/58/74/ccd31c696f047ba381f9b11a504bf1199756c3f30f3de64e3eeb83e10b4a/pyopenjtalk-0.4.1.tar.gz" \
    "$sdk/pyopenjtalk-$jt.tar.gz" d5ada46f7fc2b52c1c79c273eb9668ff6ad7ab276a8db9d8be119ef93440f0dc
if [[ ! -d "$jt_src" ]]; then
    tar -xf "$sdk/pyopenjtalk-$jt.tar.gz" -C "$sdk"
fi
if [[ ! -f "$ort_lib" ]]; then
    echo "Install onnxruntime==$ort in $deps before building; see portable_tts/README.md" >&2
    exit 2
fi
printf '%s  %s\n' f958c8c8f50a787f64cd13aa5f07710b97075d9869c6983dc0001d2452100eaa "$ort_lib" |
    shasum -a 256 -c - >/dev/null

for name in LICENSE ThirdPartyNotices.txt; do
    if [[ ! -s "$sdk/notices/ONNX-Runtime-$name" ]]; then
        curl -fsSL --retry 2 --max-time 30 "$cdn/$name" -o "$sdk/notices/ONNX-Runtime-$name.part"
        mv "$sdk/notices/ONNX-Runtime-$name.part" "$sdk/notices/ONNX-Runtime-$name"
    fi
done

build="$sdk/openjtalk-macos14"
cmake -S "$jt_src" -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 -DCMAKE_OSX_ARCHITECTURES=arm64
cmake --build "$build" -j 8

stage="$(mktemp -d "${out}.tmp.XXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
mkdir -p "$stage/lib" "$stage/notices"
cp "$ort_lib" "$stage/lib/"
cp "$sdk/notices/ONNX-Runtime-"* "$stage/notices/"
cp "$jt_src/COPYING" "$stage/notices/OpenJTalk-COPYING.txt"
cp "$jt_src/mecab/COPYING" "$stage/notices/MeCab-COPYING.txt"
cp portable_tts/RUNTIME.md "$stage/README.md"
xcrun clang++ -std=c++17 -O2 -arch arm64 -mmacosx-version-min=14.0 -fobjc-arc \
    -I "$sdk" -I "$jt_src" -framework Foundation -liconv \
    portable_tts/main.mm portable_tts/frontend.mm "$build/libopenjtalk.a" "$ort_lib" \
    -Wl,-rpath,@loader_path/lib -o "$stage/tts-synthesize"
"$stage/tts-synthesize" --help
mv "$stage" "$out"

#!/usr/bin/env bash
# Build the recompiled game + runtime as an arm64 Android command-line binary.
#   ./build_android.sh [generated_dir] [build_dir]
set -euo pipefail
cd "$(dirname "$0")"
GEN=${1:-generated}
OUT=${2:-build/android-arm64}
NDK=${ANDROID_NDK:-$(cygpath -u "$LOCALAPPDATA")/Android/Sdk/ndk/27.2.12479018}
CC="$NDK/toolchains/llvm/prebuilt/windows-x86_64/bin/clang"
TARGET=aarch64-linux-android24
FLAGS="--target=$TARGET -O2 -fwrapv -fno-strict-aliasing -ffp-contract=off -w -Iruntime -I../third_party/ffmpeg -I$GEN"
mkdir -p "$OUT/obj"
srcs=$(ls "$GEN"/*.c runtime/*.c runtime/gpu/ge.c runtime/gpu/gpu_null.c)
echo "compiling $(echo "$srcs" | wc -l) files with $(nproc) jobs..."
echo "$srcs" | xargs -P "$(nproc)" -I{} sh -c '
  src="{}"; obj="'"$OUT"'/obj/$(basename "$src" .c).o"
  if [ ! -f "$obj" ] || [ "$src" -nt "$obj" ] || [ runtime/recomp.h -nt "$obj" ] || [ runtime/kernel.h -nt "$obj" ] || [ runtime/hle.h -nt "$obj" ]; then
    "'"$CC"'" '"$FLAGS"' -c "$src" -o "$obj" || { echo "FAILED $src"; exit 255; }
  fi'
"$CC" --target=$TARGET -o "$OUT/bountyhounds" "$OUT"/obj/*.o ../third_party/ffmpeg/libavcodec/libavcodec.a ../third_party/ffmpeg/libavutil/libavutil.a -lm -ldl
ls -la "$OUT/bountyhounds"

#!/usr/bin/env bash
# Build the Android app (NativeActivity + Vulkan renderer) as a debug-signed APK.
#   ./build_apk.sh [generated_dir]
# The APK holds only code; game files are pushed to the app's data folder.
set -euo pipefail
cd "$(dirname "$0")"
GEN=${1:-generated}
OUT=build/apk
SDK=${ANDROID_SDK:-$(cygpath -u "$LOCALAPPDATA")/Android/Sdk}
NDK=$SDK/ndk/27.2.12479018
BT=$SDK/build-tools/36.0.0
PLATFORM=$SDK/platforms/android-37.0/android.jar
[ -f "$PLATFORM" ] || PLATFORM=$SDK/platforms/android-29/android.jar
JAVA_HOME=${JAVA_HOME:-"/c/Program Files/Android/Android Studio/jbr"}
export JAVA_HOME PATH="$JAVA_HOME/bin:$PATH"
CC="$NDK/toolchains/llvm/prebuilt/windows-x86_64/bin/clang"
GLSLC="$NDK/shader-tools/windows-x86_64/glslc.exe"
GLUE=$NDK/sources/android/native_app_glue
TARGET=aarch64-linux-android26
FLAGS="--target=$TARGET -O2 -fPIC -fwrapv -fno-strict-aliasing -ffp-contract=off -w -Iruntime -I../third_party/ffmpeg -I$GEN -I$GLUE"

# shaders -> runtime/gpu/shaders.h
SH=runtime/gpu/shaders
for s in ge.vert ge.frag present.vert present.frag reint.vert reint.frag ao.frag aoblur.frag; do
  if [ ! -f $SH/$s.spv ] || [ $SH/$s -nt $SH/$s.spv ]; then "$GLSLC" -O --target-env=vulkan1.1 $SH/$s -o $SH/$s.spv; fi
done
python - <<'PY'
import struct
out=['/* generated from shaders/*.spv by build_apk.sh */','#pragma once','#include <stdint.h>']
for n in ['ge.vert','ge.frag','present.vert','present.frag','reint.vert','reint.frag','ao.frag','aoblur.frag']:
    d=open('runtime/gpu/shaders/'+n+'.spv','rb').read(); w=struct.unpack('<%dI'%(len(d)//4),d)
    out.append('static const uint32_t k_%s[] = {%s};'%(n.replace('.','_'),','.join('0x%08x'%x for x in w)))
s='\n'.join(out)+'\n'
try: old=open('runtime/gpu/shaders.h').read()
except OSError: old=''
if old!=s: open('runtime/gpu/shaders.h','w').write(s)
PY

mkdir -p "$OUT/obj" "$OUT/lib/arm64-v8a"
srcs=$(ls "$GEN"/*.c runtime/*.c runtime/gpu/ge.c runtime/gpu/gpu_vk.c runtime/gpu/upscale.c android/main.c $GLUE/android_native_app_glue.c | grep -v 'runtime/cli.c')
echo "compiling $(echo "$srcs" | wc -l) files..."
echo "$srcs" | xargs -P "$(nproc)" -I{} sh -c '
  src="{}"; obj="'"$OUT"'/obj/$(basename $(dirname "$src"))_$(basename "$src" .c).o"
  if [ ! -f "$obj" ] || [ "$src" -nt "$obj" ] || [ runtime/recomp.h -nt "$obj" ] || [ runtime/hle.h -nt "$obj" ] || [ runtime/kernel.h -nt "$obj" ] || [ runtime/gpu/gpu.h -nt "$obj" ] || [ runtime/gpu/shaders.h -nt "$obj" ]; then
    "'"$CC"'" '"$FLAGS"' -c "$src" -o "$obj" || { echo "FAILED $src"; exit 255; }
  fi'
"$CC" --target=$TARGET -shared -o "$OUT/lib/arm64-v8a/libbhrecomp.so" "$OUT"/obj/*.o \
  -u ANativeActivity_onCreate -landroid -llog -lvulkan -laaudio -lz ../third_party/ffmpeg/libavcodec/libavcodec.a ../third_party/ffmpeg/libavutil/libavutil.a -lm -ldl -Wl,--exclude-libs,ALL -Wl,--no-undefined -Wl,-z,max-page-size=16384

# Java layer (settings overlay) -> classes.dex
rm -rf "$OUT/classes" && mkdir -p "$OUT/classes"
"$JAVA_HOME/bin/javac" -nowarn -source 8 -target 8 -cp "$PLATFORM" -d "$OUT/classes" $(find android/java -name '*.java') 2>&1 | grep -v "^warning\|^Note\|^1 warning" || true
(cd "$OUT" && rm -f classes.jar classes.dex && "$JAVA_HOME/bin/jar" cf classes.jar -C classes . && \
  cmd //c "$(cygpath -w "$BT/d8.bat")" --min-api 26 --lib "$(cygpath -w "$PLATFORM")" --output . classes.jar)
[ -f "$OUT/classes.dex" ] || { echo "FAILED dex"; exit 1; }

# package
rm -f "$OUT/unsigned.apk" "$OUT/aligned.apk"
# launcher icon from the user's own disc dump (not stored in the repo)
ICON_SRC="${ICON_SRC:-../disc/PSP_GAME/ICON0.PNG}"
rm -rf "$OUT/res" "$OUT/res.zip" && mkdir -p "$OUT/res"
python -I tools/make_icon.py "$ICON_SRC" "$OUT/res" || { echo "FAILED icon"; exit 1; }
"$BT/aapt2.exe" compile --dir "$OUT/res" -o "$OUT/res.zip" || { echo "FAILED res"; exit 1; }
"$BT/aapt2.exe" link -o "$OUT/unsigned.apk" --manifest android/AndroidManifest.xml -I "$PLATFORM" "$OUT/res.zip"
(cd "$OUT" && "$JAVA_HOME/bin/jar" uf unsigned.apk lib/arm64-v8a/libbhrecomp.so classes.dex 2>/dev/null || zip -q -0 unsigned.apk lib/arm64-v8a/libbhrecomp.so classes.dex)
"$BT/zipalign.exe" -f -p 16384 "$OUT/unsigned.apk" "$OUT/aligned.apk"
cmd //c "$(cygpath -w "$BT/apksigner.bat")" sign --ks "$(cygpath -w ~/.android/debug.keystore)" --ks-pass pass:android \
  --out "$(cygpath -w "$OUT/bhrecomp.apk")" "$(cygpath -w "$OUT/aligned.apk")"
ls -la "$OUT/bhrecomp.apk"

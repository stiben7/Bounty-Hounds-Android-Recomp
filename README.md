# Bounty Hounds Android Recomp (PSP → native arm64 Android)

An experimental native Android port of the PSP game **Bounty Hounds**, made by static
recompilation: the game's MIPS (Allegrex) `BOOT.BIN` is translated to C and compiled for
arm64. There is no emulator and no interpreter. The PSP's hardware and system software
are replaced by a native runtime: Vulkan graphics, AAudio sound, FFmpeg decoding for
ATRAC3+ music and PSMF cutscenes, and a high-level kernel.

> **This repository contains no game code or data.** You need your own legally obtained
> copy of Bounty Hounds (USA, ULUS10161). Everything derived from the game (`generated/`,
> `image.bin`, `lbn_map.txt`, extracted files, the app icon) is made locally from your
> dump and is gitignored. Never commit or share it.

## Status
Playable on a Snapdragon 8 Gen 2 phone at 60 FPS:
- 3D gameplay, characters, lighting, glow and depth of field, HUD
- Music, sound effects, voiced cutscenes and FMV movies
- Rendering at up to 4× (1920×1088), with optional 2×/4× texture and UI upscaling (Scale2x)
- Settings overlay (floating gear): resolution, texture upscaling, filtering, post effects,
  volume, performance stats, gear size and opacity

Still to do: better touch controls, texture replacement packs.

## What you need
- Your Bounty Hounds ISO, plus its files extracted so that `PSP_GAME/` sits in `../disc/`
- Android SDK with NDK 27.2, build-tools 36 and a platform jar; JDK (Android Studio's JBR)
- Python 3 with Pillow
- FFmpeg n7.1 source, built for arm64 as static libavcodec/libavutil in `../third_party/ffmpeg`
  (only the `h264`, `atrac3p` and `atrac3pal` decoders and the `h264` parser)
- An arm64 Android phone with Vulkan 1.1

## Build
Run from Git Bash on Windows (set `ANDROID_SDK` if your SDK is not in `%LOCALAPPDATA%\Android\Sdk`).

```bash
# 1. recompile your BOOT.BIN to C (writes generated/, which stays local)
cd tools && python -m psprecomp.generate ../../disc/PSP_GAME/SYSDIR/BOOT.BIN ../generated && cd ..

# 2. map the disc's raw sectors to files
python tools/iso_lbn_map.py <your>.iso lbn_map.txt

# 3. build the APK (the launcher icon is made from your disc's ICON0.PNG)
./build_apk.sh

# 4. install, then copy your own files to the app's data folder
export MSYS_NO_PATHCONV=1
D=/sdcard/Android/data/io.github.stiben7.bhrecomp/files
adb install -r build/apk/bhrecomp.apk
adb push generated/image.bin lbn_map.txt $D/
adb push ../disc $D/disc
```

## Layout
- `tools/psprecomp/`: the recompiler (ELF/relocation loader, function and switch-table analysis, MIPS → C codegen)
- `tools/iso_lbn_map.py`: ISO9660 extent table for raw-sector reads
- `tools/make_icon.py`: launcher icon from your own `ICON0.PNG`
- `runtime/`: native runtime: memory model, kernel/threads, HLE modules, VFPU, audio (`sas.c`, `atrac.c`), movies (`mpeg.c`)
- `runtime/gpu/`: GE command processor (`ge.c`) and Vulkan backend (`gpu_vk.c`), shaders, texture upscaler
- `android/`: NativeActivity entry point and the Java settings overlay

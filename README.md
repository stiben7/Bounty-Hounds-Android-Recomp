# Bounty Hounds native recomp (PSP → arm64 Android)

Static recompiler: MIPS Allegrex `BOOT.BIN` → C → native arm64. No emulator, no interpreter.
**Never commit `generated/`**: it is derived from the game's code (it's gitignored).

## Layout
- `tools/psprecomp/elf.py`: loads the PRX-style ELF, applies PSP relocations at base 0x08804000, reads imports/exports.
- `tools/psprecomp/analyze.py`: finds functions (entry, jal targets, relocated code pointers) and switch tables (via the relocated table and its slti/sltiu bound). Merges hand-written asm that shares tails into multi-entry clusters.
- `tools/psprecomp/codegen.py`: translates instructions to C: integer, FPU, Allegrex extras (ext/ins/seb/seh/wsbh/rotr/min/max/madd/clz), delay slots, branch-likely, switch dispatch. VFPU goes to `vfpu_exec`.
- `tools/psprecomp/generate.py`: writes `generated/` (funcs_*.c, funcs.h, func_table.c, imports.c, image.bin, recomp_info.json).
- `runtime/`: native runtime (`recomp.h` memory model + helpers, `main.c` loader, dispatch, HLE stubs).

## Build and run on the phone
```bash
cd tools && python -m psprecomp.generate <path>/PSP_GAME/SYSDIR/BOOT.BIN ../generated && cd ..
./build_android.sh                       # NDK clang, aarch64-linux-android24, ~30 s
export MSYS_NO_PATHCONV=1                # Git Bash: keep /data/local/tmp paths intact
adb push build/android-arm64/bountyhounds generated/image.bin /data/local/tmp/bh/
adb shell "cd /data/local/tmp/bh && chmod 755 bountyhounds && ./bountyhounds image.bin 400"
```

## Status (2026-12-12): milestone 1 done
- 6,813 functions / 7,031 entry points, 126 switch tables, 0 unresolved branches, 667 VFPU sites, 5 `jal 0` (unlinked weak symbols).
- Compiles cleanly for arm64. On the phone, `module_start` runs with correct SDK/compiler-version and create/start-thread calls.
- The main thread starts, calls `sceKernelAllocPartitionMemory(2, 18.5 MB)`, then stops at the first VFPU instruction (`mtv` at 0x089e7a28).

## Next (milestone 2)
- NID → name table and real kernel HLE: memory partitions, a thread scheduler (pthread baton or fibers), semaphores/event flags, callbacks.
- VFPU instructions (implement as reached; 667 sites).
- IoFileMgr on the extracted disc, then sceDisplay/sceGe → Vulkan.

"""Recompile a PSP module into C.

    python -m psprecomp.generate BOOT.BIN OUT_DIR [--per-file 300]

Writes OUT_DIR/funcs_NNN.c, funcs.h, func_table.c, imports.c and recomp_info.json.
The output is derived from the game's code: keep it out of version control.
"""
import argparse
import json
import os
from collections import Counter

from . import analyze, codegen, elf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('elf')
    ap.add_argument('out')
    ap.add_argument('--per-file', type=int, default=300)
    a = ap.parse_args()
    m = elf.load(a.elf)
    funcs, tables = analyze.discover(m)
    clusters = analyze.build_clusters(m, funcs)
    starts = set().union(*(e for _, e in clusters))
    entry_list = sorted(starts)
    imports = sorted(m.imports.items())
    imp_index = {addr: i for i, (addr, _) in enumerate(imports)}
    os.makedirs(a.out, exist_ok=True)
    stats = Counter()

    with open(os.path.join(a.out, 'funcs.h'), 'w') as h:
        h.write('#pragma once\n#include "recomp.h"\n')
        for e in entry_list:
            h.write(f'void f_{e:08x}(Ctx *c);\n')
        for addr, _ in imports:
            h.write(f'void imp_{addr:08x}(Ctx *c);\n')

    files = 0
    for i in range(0, len(clusters), a.per_file):
        with open(os.path.join(a.out, f'funcs_{files:03d}.c'), 'w') as out:
            out.write('#include "funcs.h"\n\n')
            for members, entries in clusters[i:i + a.per_file]:
                out.write(codegen.FuncGen(m, members, entries, starts, imp_index, stats).gen())
                out.write('\n\n')
        files += 1

    with open(os.path.join(a.out, 'func_table.c'), 'w') as out:
        out.write('#include "funcs.h"\n\nconst FuncEntry g_func_table[] = {\n')
        for e in entry_list:
            out.write(f'    {{0x{e:08x}u, f_{e:08x}}},\n')
        for addr, _ in imports:
            out.write(f'    {{0x{addr:08x}u, imp_{addr:08x}}},\n')
        out.write('};\n')
        out.write(f'const unsigned g_func_count = {len(entry_list) + len(imports)};\n')
        out.write(f'const uint32_t g_image_base = 0x{m.base:08x}u;\n'
                  f'const uint32_t g_image_size = 0x{len(m.image):x}u;\n'
                  f'const uint32_t g_module_entry = 0x{m.entry:08x}u;\n'
                  f'const uint32_t g_module_gp = 0x{m.gp:08x}u;\n')

    with open(os.path.join(a.out, 'imports.c'), 'w') as out:
        out.write('#include "funcs.h"\n\nconst ImportEntry g_imports[] = {\n')
        for addr, (lib, nid) in imports:
            out.write(f'    {{0x{addr:08x}u, "{lib}", 0x{nid:08x}u}},\n')
        out.write('};\n')
        out.write(f'const unsigned g_import_count = {len(imports)};\n\n')
        for i, (addr, _) in enumerate(imports):
            out.write(f'void imp_{addr:08x}(Ctx *c) {{ hle_call(c, {i}); }}\n')

    # every distinct VFPU encoding, for the runtime's --vfpu-check
    import glob, re
    words = set()
    for fn in glob.glob(os.path.join(a.out, 'funcs_*.c')):
        words |= {int(w, 16) for w in re.findall(r'vfpu_exec\(c, 0x[0-9a-f]+u, 0x([0-9a-f]+)u\)', open(fn).read())}
    with open(os.path.join(a.out, 'vfpu_words.c'), 'w') as out:
        out.write('#include <stdint.h>\nconst uint32_t g_vfpu_words[] = {\n')
        out.write(''.join(f'    0x{w:08x}u,\n' for w in sorted(words)))
        out.write(f'}};\nconst int g_vfpu_word_count = {len(words)};\n')

    info = dict(module=m.module_name, base=m.base, entry=m.entry, gp=m.gp, image_size=len(m.image),
                text=list(m.text), functions=len(funcs), clusters=len(clusters),
                multi_member_clusters=sum(1 for mem, e in clusters if len(mem) > 1), entries=len(entry_list), jump_tables=len(tables),
                imports=len(imports), files=files,
                exports={f'{k:08x}': v for k, v in m.exports.items()},
                stats={k: v for k, v in stats.items() if k != 'unsupported_kinds'},
                unsupported_kinds=dict(stats.get('unsupported_kinds', {})) if 'unsupported_kinds' in stats else {})
    with open(os.path.join(a.out, 'image.bin'), 'wb') as fimg:     # relocated memory image
        fimg.write(m.image)
    with open(os.path.join(a.out, 'recomp_info.json'), 'w') as fjs:
        json.dump(info, fjs, indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != 'exports'}, indent=1))


if __name__ == '__main__':
    main()

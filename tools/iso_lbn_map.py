"""Write the ISO9660 extent table of a UMD image: one line per file,
'<lba> <size> <path>', sorted by LBA. The runtime uses it to serve the
PSP's raw-sector paths (disc0:/sce_lbn0xLBA_size0xSIZE) from the extracted
files.  usage: iso_lbn_map.py game.iso out.txt"""
import struct
import sys

SECTOR = 2048


def walk(f, lba, size, prefix, out):
    f.seek(lba * SECTOR)
    data = f.read(size)
    pos = 0
    while pos < len(data):
        n = data[pos]
        if n == 0:                       # records never straddle sectors
            pos = (pos // SECTOR + 1) * SECTOR
            continue
        rec = data[pos:pos + n]
        ext = struct.unpack_from('<I', rec, 2)[0]
        length = struct.unpack_from('<I', rec, 10)[0]
        flags = rec[25]
        nlen = rec[32]
        name = rec[33:33 + nlen]
        pos += n
        if name in (b'\0', b'\1'):
            continue
        name = name.decode('ascii', 'replace').split(';')[0]
        path = f'{prefix}/{name}'
        if flags & 2:
            walk(f, ext, length, path, out)
        else:
            out.append((ext, length, path.lstrip('/')))


def main():
    iso, dst = sys.argv[1], sys.argv[2]
    out = []
    with open(iso, 'rb') as f:
        f.seek(16 * SECTOR)
        pvd = f.read(SECTOR)
        assert pvd[1:6] == b'CD001', 'not an ISO9660 image'
        root = pvd[156:156 + 34]
        walk(f, struct.unpack_from('<I', root, 2)[0], struct.unpack_from('<I', root, 10)[0], '', out)
    out.sort()
    with open(dst, 'w', newline='\n') as o:
        for lba, size, path in out:
            o.write(f'{lba} {size} {path}\n')
    print(f'{len(out)} files, {dst}')


if __name__ == '__main__':
    main()

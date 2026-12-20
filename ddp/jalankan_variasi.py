"""Peluncur eksperimen variasi utama (jalankan dari node 0, di folder yang sama dengan train_ddp.py dan
jalankan_eksperimen.py).

Model     : MLP 640, MLP 1280, ResNet 256, ResNet 512 (kedalaman 3; parameter MLP dan ResNet setara, rasio 1,05)
Tahap     : akum  batch accumulation a in {1, 2, 4, 8, 16, 32}, CPU dan MPS, 1 dan 2 node (mode manual)
            lsgd  local SGD H in {2, 4, 8, 16, 32} disilang penuh dengan a in {1, 2, 4, 8, 16, 32}, CPU dan MPS, 2 node
                  (H = 1 identik dengan tahap akum, dan train_ddp.py menolak --local_sgd 1)
            debug rincian waktu (--debug: komputasi, optimizer, salin CPU/GPU, tunggu, all-reduce) pada 30 epoch:
                  skema manual (a = 132, 1 dan 2 node) dan LSGD (semua H, a = 1 dan 32, 2 node), CPU dan MPS.
                  Tidak ikut 'semua'; jalankan SETELAH tahap lain selesai (--tahap debug), jangan bersamaan,
                  karena mode debug memperlambat run dan mengganggu pengukuran. DDP tidak punya rincian ini.
            Dengan --fp16, tahap akum dan lsgd juga dijalankan dengan all-reduce fp16 (tag berakhiran _fp16).
            ddp   DistributedDataParallel pada a in {1, 2, 4, 8, 16, 32}, hanya CPU, 2 node
                  (Gloo tidak mendukung tensor MPS, sehingga mode ddp tidak berjalan di MPS)

Batch efektif B_eff = n * a * m dengan micro-batch m per proses tetap (--mikro, bawaan 2). Data latih 172 baris,
jadi B_eff harus <= 172; dengan m = 2 dan 2 node, a = 32 memberi B_eff = 128 (1 langkah per epoch).

Tag hasil: perf_cpu, perf_mps, perf_cpu_lsgd8,
perf_mps_lsgd8, perf_cpu_ddp (bucket 25 MB), perf_cpu_ddpb0.1. Gunakan berkas keluaran baru untuk setiap pengaturan micro-batch.

Run yang sudah tercatat di berkas keluaran dilewati, sehingga skrip dapat dihentikan dan dilanjutkan.

Contoh:
  python3 jalankan_variasi.py --data datatrain.csv --keluaran perf_v2.jsonl --ip0 <IP_NODE_0> \
      --ssh1 <USER>@<IP_NODE_1> --ifname <ANTARMUKA> --dir <DIREKTORI_DDP> --tahap akum
  python3 jalankan_variasi.py --dry --tahap semua        # hanya cetak rencana dan jumlah run
"""
import argparse
import itertools
import sys
import time

from jalankan_eksperimen import jalankan, sudah_selesai

MODEL = [('mlp', 640), ('mlp', 1280), ('resnet', 256), ('resnet', 512)]
AKUM = [1, 2, 4, 8, 16, 32]
LSGD = [2, 4, 8, 16, 32]


def rencana(a):
    for r in _rencana(a):
        r.setdefault('epoch', a.epoch)
        r.setdefault('debug', False)
        yield r


def tag_ddp(bucket):
    return 'ddp' if bucket == 25 else f'ddpb{bucket:g}'


def _rencana(a):
    """Menghasilkan dict per run: tag, model, lebar, perangkat, mode, world, b_eff, akum, lsgd, bucket."""
    tahap = ['akum', 'lsgd', 'ddp'] if a.tahap == 'semua' else [a.tahap]  # 'debug' tidak ikut 'semua'
    model = [(m, w) for m, w in MODEL if a.model in ('semua', m)]
    for t in tahap:
        for dev in (['cpu'] if t == 'ddp' else ['cpu', 'mps']):
            if a.perangkat != 'semua' and dev != a.perangkat:
                continue
            for (m, w) in model:
                if t == 'akum':
                    for ak in a.akum_daftar:
                        for dua in (False, True):
                            yield dict(tag=f'perf_{dev}', model=m, lebar=w, perangkat=dev, mode='manual',
                                       world=2 if dua else 1, b_eff=2 * ak * a.mikro, akum=ak, lsgd=0, bucket=25.0,
                                       fp16=False)
                        if a.fp16:
                            yield dict(tag=f'perf_{dev}_fp16', model=m, lebar=w, perangkat=dev, mode='manual', world=2,
                                       b_eff=2 * ak * a.mikro, akum=ak, lsgd=0, bucket=25.0, fp16=True)
                elif t == 'lsgd':
                    for h in a.lsgd_daftar:
                        for ak in a.akum_daftar:
                            for fp in ([False, True] if a.fp16 else [False]):
                                yield dict(tag=f'perf_{dev}_lsgd{h}' + ('_fp16' if fp else ''), model=m, lebar=w,
                                           perangkat=dev, mode='manual', world=2, b_eff=2 * ak * a.mikro, akum=ak,
                                           lsgd=h, bucket=25.0, fp16=fp)
                elif t == 'debug':
                    for ak in a.akum_daftar:
                        for dua in (False, True):
                            yield dict(tag=f'perf_{dev}_debug', model=m, lebar=w, perangkat=dev, mode='manual',
                                       world=2 if dua else 1, b_eff=2 * ak * a.mikro, akum=ak, lsgd=0, bucket=25.0,
                                       fp16=False, debug=True, epoch=a.epoch_debug)
                    for h in a.lsgd_daftar:
                        for ak in a.akum_debug_lsgd:
                            yield dict(tag=f'perf_{dev}_lsgd{h}_debug', model=m, lebar=w, perangkat=dev, mode='manual',
                                       world=2, b_eff=2 * ak * a.mikro, akum=ak, lsgd=h, bucket=25.0, fp16=False,
                                       debug=True, epoch=a.epoch_debug)
                else:
                    for ak in a.akum_daftar:
                        for bk in a.bucket_daftar:
                            yield dict(tag=f'perf_{dev}_{tag_ddp(bk)}', model=m, lebar=w, perangkat=dev, mode='ddp',
                                       world=2, b_eff=2 * ak * a.mikro, akum=ak, lsgd=0, bucket=bk, fp16=False)


def perintah(a, r, seed):
    p = ['train_ddp.py', '--data', a.data, '--keluaran', a.keluaran, '--model', r['model'], '--lebar', str(r['lebar']),
         '--kedalaman', '3', '--b_eff', str(r['b_eff']), '--akumulasi', str(r['akum']), '--epoch', str(r['epoch']),
         '--seed', str(seed), '--mode', r['mode'], '--perangkat', r['perangkat'], '--tag', r['tag']]
    if r['lsgd']:
        p += ['--local_sgd', str(r['lsgd'])]
    if r['debug']:
        p += ['--debug']
    if r['fp16']:
        p += ['--komunikasi_dtype', 'fp16']
    if r['mode'] == 'ddp':
        p += ['--bucket_mb', str(r['bucket'])]
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tahap', default='semua', choices=['akum', 'lsgd', 'ddp', 'debug', 'semua'])
    ap.add_argument('--perangkat', default='semua', choices=['cpu', 'mps', 'semua'])
    ap.add_argument('--model', default='semua', choices=['mlp', 'resnet', 'semua'])
    ap.add_argument('--data')
    ap.add_argument('--keluaran', default='perf_v2.jsonl')
    ap.add_argument('--ip0', help='alamat IP node 0 pada jaringan antar-node')
    ap.add_argument('--ssh1', help='tujuan SSH node 1, mis. <USER>@<IP_NODE_1>')
    ap.add_argument('--dir', default='.', help='direktori berisi train_ddp.py (path sama di kedua node)')
    ap.add_argument('--python', default='python3')
    ap.add_argument('--ifname', default='')
    ap.add_argument('--port', type=int, default=29500)
    ap.add_argument('--mikro', type=int, default=2, help='micro-batch per proses (tetap); B_eff = n * a * mikro')
    ap.add_argument('--akum_daftar', type=int, nargs='+', default=AKUM)
    ap.add_argument('--lsgd_daftar', type=int, nargs='+', default=LSGD)
    ap.add_argument('--fp16', action='store_true', help='tambahkan varian all-reduce fp16 pada tahap akum dan lsgd')
    ap.add_argument('--bucket_daftar', type=float, nargs='+', default=[25, 0.1])
    ap.add_argument('--epoch', type=int, default=100)
    ap.add_argument('--epoch_debug', type=int, default=30, help='epoch pada tahap debug (hanya proporsi waktu yang dipakai)')
    ap.add_argument('--akum_debug_lsgd', type=int, nargs='+', default=[1, 32], help='akumulasi untuk debug local SGD')
    ap.add_argument('--ulang', type=int, default=3, help='jumlah seed')
    ap.add_argument('--batas_waktu', type=int, default=1800, help='detik per run sebelum dianggap hang')
    ap.add_argument('--dry', action='store_true', help='cetak rencana dan jumlah run, tanpa menjalankan')
    a = ap.parse_args()
    if not a.dry and not (a.data and a.ip0 and a.ssh1):
        ap.error('--data, --ip0 dan --ssh1 wajib kecuali dengan --dry')

    daftar = list(rencana(a))
    for r in daftar:
        if r['b_eff'] > 172:
            raise SystemExit(f'B_eff={r["b_eff"]} melebihi 172 data latih (a={r["akum"]}, mikro={a.mikro})')
    total = len(daftar) * a.ulang
    ringkas = {}
    for r in daftar:
        k = (r['tag'].split('_', 2)[-1] if r['tag'].count('_') > 1 else 'akum', r['perangkat'])
        ringkas[k] = ringkas.get(k, 0) + a.ulang
    print(f'{len(daftar)} konfigurasi x {a.ulang} seed = {total} run', flush=True)
    for k, v in sorted(ringkas.items()):
        print(f'  {k[0]:<10s} {k[1]:<4s} {v} run')
    if a.dry:
        return

    selesai = sudah_selesai(a.keluaran)
    n, port = 0, a.port
    for r, seed in itertools.product(daftar, range(a.ulang)):
        n += 1
        port += 1
        kunci = (r['tag'], r['model'], r['lebar'], 3, r['b_eff'], r['akum'], r['epoch'], seed, r['world'])
        nama = (f'{r["tag"]} {r["model"]}{r["lebar"]} a={r["akum"]} b_eff={r["b_eff"]} seed={seed} '
                f'mesin={r["world"]}')
        if kunci in selesai:
            print(f'[{n}/{total}] {nama} sudah ada, dilewati', flush=True)
            continue
        t0 = time.time()
        rc = jalankan(a, perintah(a, r, seed), r['world'] == 2, port)
        print(f'[{n}/{total}] {nama} rc={rc} {time.time() - t0:.0f} d', flush=True)
        if rc:
            print('  GAGAL, lanjut ke konfigurasi berikutnya', file=sys.stderr)


if __name__ == '__main__':
    main()

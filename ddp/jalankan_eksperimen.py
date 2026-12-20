"""Peluncur eksperimen: 1 mesin (baseline) vs 2 mesin Mac Mini, hasil ditambahkan ke satu berkas JSONL.

Dijalankan dari node 0. Node 1 dijangkau lewat SSH tanpa kata sandi; direktori proyek dan data berada di
penyimpanan bersama dengan path yang sama di kedua node.

Tahap:
  pilot   : model x lebar x akumulasi (micro-batch per proses tetap), untuk memilih konfigurasi yang
            memperlihatkan bottleneck bandwidth dan pemulihannya oleh akumulasi gradien
  kasus1  : B_eff tetap, 1 vs 2 mesin
  kasus2  : variasi ukuran mini-batch pada 2 mesin (dengan baseline 1 mesin pada B_eff sama)
  kasus3  : variasi akumulasi gradien, 1 vs 2 mesin pada B_eff sama

Contoh:
  python jalankan_eksperimen.py --tahap pilot --ip0 <IP_NODE_0> --ssh1 <USER>@<IP_NODE_1> \
      --data zif_data_siap.csv --keluaran hasil.jsonl --ifname <ANTARMUKA>
"""
import argparse
import itertools
import json
import os
import shlex
import signal
import subprocess
import sys
import time

PILOT_LEBAR = {'mlp': [256, 1024, 4096], 'resnet': [256, 512, 1024]}


def perintah_latih(a, model, lebar, b_eff, akum, epoch, seed, tag):
    return ['train_ddp.py', '--data', a.data, '--keluaran', a.keluaran, '--model', model, '--lebar', str(lebar),
            '--kedalaman', str(a.kedalaman), '--b_eff', str(b_eff), '--akumulasi', str(akum), '--epoch', str(epoch),
            '--seed', str(seed), '--mode', a.mode, '--perangkat', a.perangkat, '--tag', tag]


def bangunkan_node(a, coba=5):
    """Koneksi pertama setelah node idle dapat timeout (node tertidur); ulangi sampai SSH menjawab."""
    for i in range(coba):
        r = subprocess.run(['ssh', '-o', 'ConnectTimeout=10', a.ssh1, 'true'], capture_output=True)
        if r.returncode == 0:
            return
        time.sleep(2)
    raise SystemExit(f'SSH ke {a.ssh1} gagal setelah {coba} percobaan')


def _tunggu(proc, batas):
    """Tunggu proses; saat timeout seluruh grup proses (torchrun + worker) dimatikan, bukan hanya shell-nya."""
    try:
        return proc.wait(timeout=batas)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        return 124


def jalankan(a, argumen, dua_mesin, port):
    py = shlex.quote(a.python)
    if not dua_mesin:
        cmd = f'cd {shlex.quote(a.dir)} && {py} ' + ' '.join(map(shlex.quote, argumen))
        return _tunggu(subprocess.Popen(['bash', '-lc', cmd], start_new_session=True), a.batas_waktu)
    def torchrun(rank):
        lingk = f'GLOO_SOCKET_IFNAME={a.ifname} ' if a.ifname else ''
        return (f'cd {shlex.quote(a.dir)} && {lingk}caffeinate -dimsu {py} -m torch.distributed.run --nnodes=2 --nproc_per_node=1 '
                f'--node_rank={rank} --master_addr={a.ip0} --master_port={port} ' + ' '.join(map(shlex.quote, argumen)))
    bangunkan_node(a)
    p1 = subprocess.Popen(['ssh', '-o', 'ConnectTimeout=20', a.ssh1, 'bash -lc ' + shlex.quote(torchrun(1))],
                          start_new_session=True)
    p0 = subprocess.Popen(['bash', '-lc', torchrun(0)], start_new_session=True)
    r0 = _tunggu(p0, a.batas_waktu)
    r1 = _tunggu(p1, 60 if r0 != 124 else 1)
    if r0 == 124 or r1 == 124:
        # bersihkan sisa proses pada kedua node agar tidak mengganggu run berikutnya
        subprocess.run(['pkill', '-f', f'master_port={port}'])
        subprocess.run(['pkill', '-f', 'train_ddp.py'])
        subprocess.run(['ssh', '-o', 'ConnectTimeout=20', a.ssh1, f'pkill -f master_port={port}; pkill -f train_ddp.py'])
        return 124
    return r0 or r1


def daftar_konfigurasi(a):
    """Menghasilkan (model, lebar, b_eff, akumulasi, tag). Setiap konfigurasi dijalankan pada 1 dan 2 mesin."""
    if a.tahap == 'pilot':
        for model in ['mlp', 'resnet']:
            for lebar in PILOT_LEBAR[model]:
                for akum in a.akum_pilot:
                    yield model, lebar, a.mikro * 2 * akum, akum, 'pilot'
    elif a.tahap == 'kasus1':
        yield a.model, a.lebar, a.b_eff, 1, 'kasus1'
    elif a.tahap == 'kasus2':
        for m in a.mikro_daftar:
            yield a.model, a.lebar, m * 2, 1, 'kasus2'
    elif a.tahap == 'kasus3':
        for akum in a.akum_daftar:
            yield a.model, a.lebar, a.mikro * 2 * akum, akum, 'kasus3'


def sudah_selesai(path):
    """Kunci run yang sudah tercatat di berkas keluaran, agar peluncur dapat dilanjutkan tanpa menduplikasi."""
    selesai = set()
    if os.path.exists(path):
        for baris in open(path):
            try:
                r = json.loads(baris)
                selesai.add((r['tag'], r['model'], r['lebar'], r['kedalaman'], r['b_eff'], r['akumulasi'],
                             r['epoch'], r['seed'], r['world']))
            except (ValueError, KeyError):
                pass
    return selesai


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tahap', required=True, choices=['pilot', 'kasus1', 'kasus2', 'kasus3'])
    ap.add_argument('--data', required=True)
    ap.add_argument('--keluaran', required=True)
    ap.add_argument('--ip0', required=True, help='alamat IP node 0 (rank 0) pada jaringan Ethernet antar-node')
    ap.add_argument('--ssh1', required=True, help='tujuan SSH node 1, mis. <USER>@<IP_NODE_1>')
    ap.add_argument('--dir', default='.', help='direktori berisi train_ddp.py (path sama di kedua node)')
    ap.add_argument('--python', default='python3')
    ap.add_argument('--ifname', default='', help='antarmuka jaringan untuk gloo, mis. nama antarmuka')
    ap.add_argument('--mode', default='ddp', choices=['ddp', 'manual'])
    ap.add_argument('--perangkat', default='cpu', choices=['cpu', 'mps'])
    ap.add_argument('--model', default='mlp', choices=['mlp', 'resnet'])
    ap.add_argument('--lebar', type=int, default=1024)
    ap.add_argument('--kedalaman', type=int, default=3)
    ap.add_argument('--b_eff', type=int, default=64)
    ap.add_argument('--mikro', type=int, default=4, help='micro-batch per proses pada kasus3 dan pilot')
    ap.add_argument('--mikro_daftar', type=int, nargs='+', default=[2, 4, 8, 16, 32])
    ap.add_argument('--akum_daftar', type=int, nargs='+', default=[1, 2, 4, 8, 16])
    ap.add_argument('--akum_pilot', type=int, nargs='+', default=[1, 4, 16])
    ap.add_argument('--epoch', type=int, default=100)
    ap.add_argument('--ulang', type=int, default=3, help='jumlah ulangan (seed berbeda)')
    ap.add_argument('--port', type=int, default=29500)
    ap.add_argument('--batas_waktu', type=int, default=900, help='detik per run sebelum dianggap hang')
    a = ap.parse_args()
    if a.tahap == 'pilot':
        a.epoch, a.ulang = min(a.epoch, 30), 1

    konfigurasi = list(daftar_konfigurasi(a))
    total = len(konfigurasi) * a.ulang * 2
    print(f'{len(konfigurasi)} konfigurasi x {a.ulang} ulangan x 2 (1 dan 2 mesin) = {total} run', flush=True)
    selesai = sudah_selesai(a.keluaran)
    n, port = 0, a.port
    for (model, lebar, b_eff, akum, tag), seed in itertools.product(konfigurasi, range(a.ulang)):
        for dua in (False, True):
            n += 1
            port += 1
            if (tag, model, lebar, a.kedalaman, b_eff, akum, a.epoch, seed, 2 if dua else 1) in selesai:
                print(f'[{n}/{total}] {tag} {model} lebar={lebar} b_eff={b_eff} seed={seed} '
                      f'mesin={2 if dua else 1} sudah ada, dilewati', flush=True)
                continue
            t0 = time.time()
            rc = jalankan(a, perintah_latih(a, model, lebar, b_eff, akum, a.epoch, seed, tag), dua, port)
            print(f'[{n}/{total}] {tag} {model} lebar={lebar} b_eff={b_eff} akum={akum} seed={seed} '
                  f'mesin={2 if dua else 1} rc={rc} {time.time() - t0:.0f} d', flush=True)
            if rc:
                print('  GAGAL, lanjut ke konfigurasi berikutnya', file=sys.stderr)


if __name__ == '__main__':
    main()

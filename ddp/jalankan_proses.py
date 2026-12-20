"""Strong dan weak scaling CPU dan MPS pada 1, 2, 4, 8, 16 proses di dua node (jalankan dari node 0).

1 proses berjalan di node 0; n >= 2 proses dibagi rata, n/2 proses per node. Tiap proses memakai 1 thread.
  strong : 172 data latih tetap, B_eff = 16
  weak   : data latih digandakan n kali (172 n baris), B_eff = 4 n, jadi beban tiap proses tetap
Data weak dibuat otomatis di folder --dir lalu dikirim ke node 1.

  python3 jalankan_proses.py --ip0 <IP_NODE_0> --ssh1 <USER>@<IP_NODE_1>
"""
import argparse
import csv
import itertools
import os
import shlex
import subprocess
import time

from jalankan_eksperimen import _tunggu, bangunkan_node, sudah_selesai

MODEL = [('mlp', 640), ('mlp', 1280), ('resnet', 256), ('resnet', 512)]
PROSES = [1, 2, 4, 8, 16]
B_EFF = 16          # strong
B_WEAK = 4          # weak: data per proses per langkah


def data_weak(a, n):
    """Data latih ditulis n kali, data uji sekali; disalin juga ke node 1."""
    if n == 1:
        return a.data
    nama = f'zif_data_weak{n}.csv'
    jalur = os.path.join(a.dir, nama)
    with open(a.data) as f:
        kepala, *baris = f.read().splitlines()
    kolom = next(csv.reader([kepala])).index('split')
    latih = [b for b in baris if next(csv.reader([b]))[kolom] == 'latih']
    uji = [b for b in baris if next(csv.reader([b]))[kolom] == 'uji']
    with open(jalur, 'w') as f:
        f.write('\n'.join([kepala] + latih * n + uji) + '\n')
    with open(jalur, 'rb') as f:
        if subprocess.run(['ssh', a.ssh1, f'cat > {shlex.quote(jalur)}'], stdin=f).returncode:
            raise SystemExit(f'gagal mengirim {nama} ke node 1')
    print(f'{nama}: {len(latih) * n} data latih, {len(uji)} data uji', flush=True)
    return nama


def jalankan(a, argumen, n, port):
    py = shlex.quote(a.python)
    perintah = ' '.join(map(shlex.quote, argumen))
    masuk = f'cd {shlex.quote(a.dir)} && OMP_NUM_THREADS=1 '
    if n == 1:
        p = subprocess.Popen(['bash', '-lc', f'{masuk}caffeinate -dimsu {py} {perintah}'], start_new_session=True)
        return _tunggu(p, a.batas_waktu)

    ifn = f'GLOO_SOCKET_IFNAME={a.ifname} ' if a.ifname else ''

    def torchrun(rank):
        return (f'{masuk}{ifn}caffeinate -dimsu {py} -m torch.distributed.run '
                f'--nnodes=2 --nproc_per_node={n // 2} --node_rank={rank} '
                f'--master_addr={a.ip0} --master_port={port} {perintah}')

    bangunkan_node(a)
    p1 = subprocess.Popen(['ssh', '-o', 'ConnectTimeout=20', a.ssh1, 'bash -lc ' + shlex.quote(torchrun(1))],
                          start_new_session=True)
    p0 = subprocess.Popen(['bash', '-lc', torchrun(0)], start_new_session=True)
    r0 = _tunggu(p0, a.batas_waktu)
    r1 = _tunggu(p1, 60 if r0 != 124 else 1)
    if 124 in (r0, r1):     # bersihkan sisa proses run ini pada kedua node
        subprocess.run(['pkill', '-f', f'master_port={port}'])
        subprocess.run(['ssh', '-o', 'ConnectTimeout=20', a.ssh1, f'pkill -f master_port={port}'])
        return 124
    return r0 or r1


ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--tahap', default='utama', choices=['uji', 'utama'])
ap.add_argument('--data', default='zif_data_siap.csv')
ap.add_argument('--ip0')
ap.add_argument('--ssh1')
ap.add_argument('--dir', default=os.path.dirname(os.path.abspath(__file__)))
ap.add_argument('--python', default='python3')
ap.add_argument('--ifname', default='')
ap.add_argument('--port', type=int, default=29700)
ap.add_argument('--batas_waktu', type=int, default=3600)
ap.add_argument('--dry', action='store_true')
a = ap.parse_args()

# uji: MLP 640, 1 seed, 10 epoch
epoch = 10 if a.tahap == 'uji' else 100
# CPU didahulukan, lalu MPS
daftar = list(itertools.product(['cpu', 'mps'], ['strong', 'weak'], MODEL, PROSES, range(3)))
if a.tahap == 'uji':
    daftar = [(d, j, ('mlp', 640), n, 0) for d in ('cpu', 'mps') for j in ('strong', 'weak') for n in PROSES]
awalan = 'uji' if a.tahap == 'uji' else 'perf'
print(f'{len(daftar)} run, {epoch} epoch, hasil: {awalan}_(strong|weak)_(cpu|mps).jsonl')
if a.dry:
    for dev, jenis, (m, w), n, seed in daftar:
        print(f'  {dev} {jenis} {m}{w} proses={n} seed={seed} b_eff={B_EFF if jenis == "strong" else B_WEAK * n}')
    raise SystemExit
if not (a.ip0 and a.ssh1):
    ap.error('--ip0 dan --ssh1 wajib')
a.data = os.path.abspath(a.data)

berkas = {(d, j): f'{awalan}_{j}_{d}.jsonl' for d in ('cpu', 'mps') for j in ('strong', 'weak')}
selesai = {k: sudah_selesai(os.path.join(a.dir, f)) for k, f in berkas.items()}
data = {}
for i, (dev, jenis, (m, w), n, seed) in enumerate(daftar, 1):
    nama = f'[{i}/{len(daftar)}] {dev} {jenis} {m}{w} proses={n} seed={seed}'
    tag = 'proses' if jenis == 'strong' else 'proses_weak'
    b_eff = B_EFF if jenis == 'strong' else B_WEAK * n
    if (tag, m, w, 3, b_eff, 1, epoch, seed, n) in selesai[dev, jenis]:
        print(nama, 'sudah ada, dilewati', flush=True)
        continue
    if jenis == 'weak' and n not in data:
        data[n] = data_weak(a, n)
    argumen = ['train_ddp.py', '--data', a.data if jenis == 'strong' else data[n], '--keluaran', berkas[dev, jenis],
               '--model', m, '--lebar', str(w), '--kedalaman', '3', '--b_eff', str(b_eff), '--akumulasi', '1',
               '--epoch', str(epoch), '--seed', str(seed), '--mode', 'manual', '--perangkat', dev,
               '--thread', '1', '--tag', tag]
    t0 = time.time()
    rc = jalankan(a, argumen, n, a.port + i)
    print(f'{nama} rc={rc} {time.time() - t0:.0f} d', flush=True)

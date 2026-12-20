"""Weak scaling kondisi standar pada dua node (jalankan dari node 0)."""
import argparse
import itertools
import os
import subprocess
import time

from jalankan_eksperimen import jalankan, sudah_selesai

MODEL = [('mlp', 640), ('mlp', 1280), ('resnet', 256), ('resnet', 512)]
B_EFF = 8          # 4 data per node x 2 node

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--tahap', default='utama', choices=['uji', 'utama', 'debug'])
ap.add_argument('--data', default='zif_data_weak.csv')
ap.add_argument('--ip0', help='IP node 0')
ap.add_argument('--ssh1', help='mis. <USER>@<IP_NODE_1>')
ap.add_argument('--dir', default=os.path.dirname(os.path.abspath(__file__)))
ap.add_argument('--python', default='python3')
ap.add_argument('--ifname', default='')
ap.add_argument('--port', type=int, default=29600)
ap.add_argument('--batas_waktu', type=int, default=1800)
ap.add_argument('--dry', action='store_true')
a = ap.parse_args()

epoch = {'uji': 2, 'utama': 100, 'debug': 30}[a.tahap]
keluaran = {'uji': 'uji_weak.jsonl', 'utama': 'perf_weak.jsonl', 'debug': 'perf_weak_debug.jsonl'}[a.tahap]
akhiran = '_debug' if a.tahap == 'debug' else ''

daftar = list(itertools.product(['cpu', 'mps'], MODEL, range(3)))
if a.tahap == 'uji':
    daftar = [('cpu', ('mlp', 640), 0)]
print(f'{len(daftar)} run, {epoch} epoch, hasil: {keluaran}')

if a.dry:
    for dev, (m, w), seed in daftar:
        print(f'  weak_{dev}{akhiran} {m}{w} seed={seed} b_eff={B_EFF}')
    raise SystemExit
if not (a.ip0 and a.ssh1):
    ap.error('--ip0 dan --ssh1 wajib')

# data harus ada di kedua node
jalur = os.path.join(a.dir, a.data)
if not os.path.exists(jalur):
    raise SystemExit(f'{jalur} tidak ada di node 0')
if subprocess.run(['ssh', a.ssh1, f'test -f "{jalur}"']).returncode:
    raise SystemExit(f'{jalur} tidak ada di node 1 (atau SSH gagal)')

selesai = sudah_selesai(os.path.join(a.dir, keluaran))
for n, (dev, (m, w), seed) in enumerate(daftar, 1):
    tag = f'weak_{dev}{akhiran}'
    nama = f'[{n}/{len(daftar)}] {tag} {m}{w} seed={seed}'
    if (tag, m, w, 3, B_EFF, 1, epoch, seed, 2) in selesai:
        print(nama, 'sudah ada, dilewati', flush=True)
        continue
    perintah = ['train_ddp.py', '--data', a.data, '--keluaran', keluaran, '--model', m, '--lebar', str(w),
                '--kedalaman', '3', '--b_eff', str(B_EFF), '--akumulasi', '1', '--epoch', str(epoch),
                '--seed', str(seed), '--mode', 'manual', '--perangkat', dev, '--tag', tag]
    if a.tahap == 'debug':
        perintah.append('--debug')
    t0 = time.time()
    rc = jalankan(a, perintah, True, a.port + n)
    print(f'{nama} rc={rc} {time.time() - t0:.0f} d', flush=True)

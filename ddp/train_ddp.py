"""Pelatihan MLP / ResNet tabular untuk klasifikasi ZIF dengan data parallelism (PyTorch DDP).

Satu proses = baseline (tanpa pembungkus DDP). Dua proses atau lebih = data parallel, gradien dirata-ratakan
dengan all-reduce (backend gloo). Ukuran batch efektif B_eff dan jumlah langkah akumulasi A ditentukan oleh
argumen, sehingga 1 proses dan N proses pada B_eff dan A yang sama menghitung gradien yang setara secara matematis.

Contoh:
  python train_ddp.py --data zif_data_siap.csv --keluaran hasil.jsonl --model mlp --lebar 1024 --b_eff 64
  torchrun --nnodes=2 --nproc_per_node=1 --node_rank=0 --master_addr=IP --master_port=29500 train_ddp.py ...
"""
import argparse
import datetime
import faulthandler
import json
import os
import socket
import time

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

BUKAN_FITUR = {'qmof_id', 'KH', 'KH_err', 'rel_err', 'cycles', 'split', 'label', 'pld_kecil',
               'seconds', 'q_net', 'KH_nol', 'jarak', 'ambigu'}


# ---------------------------------------------------------------- data
def muat_data(path, perangkat):
    df = pd.read_csv(path)
    fitur = [c for c in df.columns if c not in BUKAN_FITUR and df[c].nunique() > 1]
    latih, uji = df[df.split == 'latih'], df[df.split == 'uji']
    Xl, Xu = latih[fitur].to_numpy(float), uji[fitur].to_numpy(float)
    # log1p untuk kolom tak negatif yang miring (skewness data latih > 2); semua statistik dari data latih saja
    miring = [i for i, c in enumerate(fitur) if latih[c].min() >= 0 and latih[c].skew() > 2]
    for i in miring:
        Xl[:, i], Xu[:, i] = np.log1p(Xl[:, i]), np.log1p(Xu[:, i])
    mu, sd = Xl.mean(0), Xl.std(0)
    sd[sd == 0] = 1.0
    Xl, Xu = (Xl - mu) / sd, (Xu - mu) / sd
    t = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt, device=perangkat)
    return (t(Xl), t(latih.label.to_numpy(), torch.float32), t(Xu), uji.label.to_numpy().astype(int), fitur)


# ---------------------------------------------------------------- model
class MLP(nn.Module):
    """MLP tabular (Gorishniy dkk., 2021): blok Linear-ReLU-Dropout, kepala Linear."""
    def __init__(self, d_in, lebar, kedalaman, dropout=0.0):
        super().__init__()
        lap, d = [], d_in
        for _ in range(kedalaman):
            lap += [nn.Linear(d, lebar), nn.ReLU(), nn.Dropout(dropout)]
            d = lebar
        self.badan, self.kepala = nn.Sequential(*lap), nn.Linear(d, 1)

    def forward(self, x):
        return self.kepala(self.badan(x)).squeeze(-1)


class BlokResNet(nn.Module):
    def __init__(self, d, faktor, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.lin1, self.lin2 = nn.Linear(d, d * faktor), nn.Linear(d * faktor, d)
        self.act, self.drop = nn.ReLU(), nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(self.lin2(self.drop(self.act(self.lin1(self.norm(x))))))


class ResNetTabular(nn.Module):
    """ResNet tabular (Gorishniy dkk., 2021); BatchNorm diganti LayerNorm agar hasil tidak bergantung pada
    pembagian batch antar proses."""
    def __init__(self, d_in, lebar, kedalaman, dropout=0.0, faktor=2):
        super().__init__()
        self.masuk = nn.Linear(d_in, lebar)
        self.blok = nn.Sequential(*[BlokResNet(lebar, faktor, dropout) for _ in range(kedalaman)])
        self.kepala = nn.Sequential(nn.LayerNorm(lebar), nn.ReLU(), nn.Linear(lebar, 1))

    def forward(self, x):
        return self.kepala(self.blok(self.masuk(x))).squeeze(-1)


def buat_model(nama, d_in, lebar, kedalaman):
    return (MLP if nama == 'mlp' else ResNetTabular)(d_in, lebar, kedalaman)


# ---------------------------------------------------------------- komunikasi
def rata_manual(ts, world, ukur=None, dtype=torch.float32):
    """Rata-rata sekumpulan tensor antar-proses (diubah di tempat): digabung, dipindah ke CPU (gloo tidak mendukung
    tensor MPS), all-reduce, disalin kembali. Dengan dtype=float16 data dikirim setengah ukuran (dibagi world dulu
    agar jumlah antar-proses tidak melewati rentang fp16); hasilnya dikembalikan ke float32.

    Bila `ukur` (fungsi yang menunggu GPU selesai) diberikan, mengembalikan waktu empat tahap (detik):
      salin_cpu : tensor digabung, dikonversi, dan dipindah ke CPU (termasuk menunggu GPU)
      tunggu    : menunggu rank lain tiba (barrier); selisih kecepatan komputasi antar-rank, bukan jaringan
      allreduce : all-reduce murni setelah semua rank siap, jadi inilah waktu komunikasi
      salin_gpu : hasil rata-rata disalin kembali ke perangkat
    """
    t = time.perf_counter
    t0 = t()
    datar = torch.cat([x.reshape(-1) for x in ts])
    if dtype != torch.float32:
        datar = (datar / world).to(dtype)
    datar = datar.cpu()
    t1 = t()
    if ukur is not None:
        dist.barrier()
    t2 = t()
    dist.all_reduce(datar)
    t3 = t()
    if dtype == torch.float32:
        datar /= world
    else:
        datar = datar.float()
    i = 0
    for x in ts:
        n = x.numel()
        x.copy_(datar[i:i + n].view_as(x))
        i += n
    if ukur is not None:
        ukur()
        return t1 - t0, t2 - t1, t3 - t2, t() - t3


def rata_gradien_manual(parameter, world, ukur=None, dtype=torch.float32):
    """Pengganti DDP: rata-rata gradien semua parameter."""
    return rata_manual([p.grad for p in parameter if p.grad is not None], world, ukur, dtype)


def rata_parameter_manual(parameter, world, ukur=None):
    """Local SGD: rata-rata bobot (selalu float32, bobot tidak dikompresi)."""
    return rata_manual([p.data for p in parameter], world, ukur)


def rata_parameter_delta_fp16(parameter, world, ref, ukur=None):
    """Local SGD + fp16: yang dikirim hanya selisih bobot terhadap bobot sinkron terakhir (ref, identik di semua node),
    dalam fp16. Galat pembulatan sebanding dengan selisih yang kecil, bukan dengan nilai bobot."""
    ts = [p.data for p in parameter]
    t = time.perf_counter
    t0 = t()
    cur = torch.cat([x.reshape(-1) for x in ts]).cpu().float()
    delta = ((cur - ref) / world).to(torch.float16)
    t1 = t()
    if ukur is not None:
        dist.barrier()
    t2 = t()
    dist.all_reduce(delta)
    t3 = t()
    ref += delta.float()
    i = 0
    for x in ts:
        n = x.numel()
        x.copy_(ref[i:i + n].view_as(x))
        i += n
    if ukur is not None:
        ukur()
        return t1 - t0, t2 - t1, t3 - t2, t() - t3


def uji_allreduce(n_float, perangkat, ulang=10, dtype=torch.float32):
    """Waktu all-reduce satu tensor sebesar gradien (ms), tanpa komputasi apa pun."""
    x = torch.zeros(n_float, dtype=dtype)
    for _ in range(3):
        dist.all_reduce(x)
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(ulang):
        dist.all_reduce(x)
    return (time.perf_counter() - t0) / ulang * 1000


def metrik(model, X, y_np):
    model.eval()
    with torch.no_grad():
        p = (torch.sigmoid(model(X)) > 0.5).cpu().numpy().astype(int)
    model.train()
    return dict(accuracy=accuracy_score(y_np, p), precision=precision_score(y_np, p, zero_division=0),
                recall=recall_score(y_np, p, zero_division=0), f1=f1_score(y_np, p, zero_division=0))


# ---------------------------------------------------------------- utama
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--keluaran', required=True)
    ap.add_argument('--model', choices=['mlp', 'resnet'], default='mlp')
    ap.add_argument('--lebar', type=int, default=256)
    ap.add_argument('--kedalaman', type=int, default=3)
    ap.add_argument('--b_eff', type=int, default=64, help='batch efektif global per langkah optimizer')
    ap.add_argument('--akumulasi', type=int, default=1, help='jumlah micro-batch per langkah optimizer')
    ap.add_argument('--epoch', type=int, default=100)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--mode', choices=['ddp', 'manual'], default='ddp')
    ap.add_argument('--perangkat', choices=['cpu', 'mps'], default='cpu')
    ap.add_argument('--thread', type=int, default=0, help='0 = bawaan PyTorch')
    ap.add_argument('--tag', default='')
    ap.add_argument('--timeout_kolektif', type=int, default=1800, help='detik sebelum operasi kolektif gloo dianggap gagal')
    ap.add_argument('--komunikasi_dtype', choices=['fp32', 'fp16'], default='fp32', help='tipe data gradien saat all-reduce (hanya mode manual)')
    ap.add_argument('--local_sgd', type=int, default=0, help='0 = rata-rata gradien tiap langkah (bawaan); K>=2 = tiap node memakai gradien lokalnya dan bobot dirata-ratakan tiap K langkah (hanya mode manual)')
    ap.add_argument('--bucket_mb', type=float, default=25.0, help='ukuran bucket gradien DDP dalam MB (hanya mode ddp; 25 = bawaan PyTorch)')
    ap.add_argument('--debug', action='store_true', help='rincian waktu per epoch (komputasi, sinkronisasi gradien, optimizer); sedikit memperlambat')
    a = ap.parse_args()

    if a.local_sgd == 1 or a.local_sgd < 0:
        raise SystemExit('--local_sgd harus 0 (mati) atau >= 2')
    dtype_komunikasi = torch.float16 if a.komunikasi_dtype == 'fp16' else torch.float32
    t_proses0 = time.perf_counter()
    world = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    if world > 1:
        if a.debug:
            faulthandler.dump_traceback_later(90, repeat=True)   # jejak tumpukan tiap 90 s jika proses tersangkut
        dist.init_process_group('gloo', timeout=datetime.timedelta(seconds=a.timeout_kolektif))
    if a.thread:
        torch.set_num_threads(a.thread)
    if world > 1 and a.mode != 'manual' and (a.local_sgd or a.komunikasi_dtype != 'fp32'):
        raise SystemExit('--local_sgd dan --komunikasi_dtype fp16 hanya untuk --mode manual')
    if a.b_eff % (world * a.akumulasi):
        raise SystemExit(f'b_eff={a.b_eff} harus habis dibagi world*akumulasi={world * a.akumulasi}')
    m = a.b_eff // (world * a.akumulasi)          # ukuran micro-batch per proses

    torch.manual_seed(a.seed)
    t_muat0 = time.perf_counter()
    Xl, yl, Xu, yu_np, fitur = muat_data(a.data, a.perangkat)
    detik_muat_data = time.perf_counter() - t_muat0
    yl_np = yl.cpu().numpy().astype(int)
    N = len(Xl)
    model = buat_model(a.model, Xl.shape[1], a.lebar, a.kedalaman).to(a.perangkat)
    n_param = sum(p.numel() for p in model.parameters())
    pakai_ddp = world > 1 and a.mode == 'ddp'
    if world > 1 and not pakai_ddp:               # mode manual: samakan parameter awal
        buf = torch.cat([p.data.reshape(-1) for p in model.parameters()]).cpu()
        dist.broadcast(buf, 0)
        i = 0
        for p in model.parameters():
            p.data.copy_(buf[i:i + p.numel()].view_as(p.data)); i += p.numel()
    wadah = (torch.nn.parallel.DistributedDataParallel(model, bucket_cap_mb=a.bucket_mb) if pakai_ddp else model)
    ref_bobot = None                               # local SGD + fp16: bobot sinkron terakhir (sama di semua node)
    if world > 1 and a.local_sgd and a.komunikasi_dtype == 'fp16':
        ref_bobot = torch.cat([p.data.reshape(-1) for p in model.parameters()]).cpu().float()

    def rata_bobot(ukur=None):
        if ref_bobot is not None:
            return rata_parameter_delta_fp16(model.parameters(), world, ref_bobot, ukur)
        return rata_parameter_manual(model.parameters(), world, ukur)
    opt = torch.optim.Adam(wadah.parameters(), lr=a.lr)
    lossf = nn.BCEWithLogitsLoss()

    allreduce_ms = uji_allreduce(n_param, a.perangkat, dtype=dtype_komunikasi) if world > 1 else 0.0
    langkah_per_epoch = N // a.b_eff               # sisa data (drop_last) diacak ulang tiap epoch
    if langkah_per_epoch == 0:
        raise SystemExit(f'b_eff={a.b_eff} lebih besar dari jumlah data latih {N}')

    def tunggu():                                  # MPS asinkron: tunggu GPU selesai sebelum membaca jam
        if a.perangkat == 'mps':
            torch.mps.synchronize()

    waktu_epoch, rincian = [], []
    langkah_global = 0
    if world > 1:
        dist.barrier()
    detik_siap = time.perf_counter() - t_proses0
    for ep in range(a.epoch):
        urut = torch.randperm(N, generator=torch.Generator().manual_seed(a.seed * 100003 + ep))
        if world > 1:
            dist.barrier()
        t_komp = t_sink = t_opt = 0.0
        t_salin = t_tunggu = t_ar = t_balik = 0.0
        t0 = time.perf_counter()
        for e in range(langkah_per_epoch):
            idx_e = urut[e * a.b_eff:(e + 1) * a.b_eff]
            opt.zero_grad(set_to_none=True)
            for j in range(a.akumulasi):
                blok = idx_e[j * (world * m):(j + 1) * (world * m)]
                saya = blok[rank * m:(rank + 1) * m]
                x, y = Xl[saya], yl[saya]
                terakhir = (j == a.akumulasi - 1)
                if a.debug:
                    tunggu(); ta = time.perf_counter()
                if pakai_ddp and not terakhir:
                    with wadah.no_sync():
                        loss = lossf(wadah(x), y) / a.akumulasi
                        loss.backward()
                else:
                    loss = lossf(wadah(x), y) / a.akumulasi
                    loss.backward()
                if a.debug:
                    tunggu(); t_komp += time.perf_counter() - ta
            if world > 1 and not pakai_ddp and not a.local_sgd:
                if a.debug:
                    tb = time.perf_counter()
                    w = rata_gradien_manual(model.parameters(), world, ukur=tunggu, dtype=dtype_komunikasi)
                    t_sink += time.perf_counter() - tb
                    t_salin += w[0]; t_tunggu += w[1]; t_ar += w[2]; t_balik += w[3]
                else:
                    rata_gradien_manual(model.parameters(), world, dtype=dtype_komunikasi)
            if a.debug:
                tc = time.perf_counter()
            opt.step()
            if a.debug:
                tunggu(); t_opt += time.perf_counter() - tc
            langkah_global += 1
            if world > 1 and a.local_sgd and (langkah_global % a.local_sgd == 0 or (ep == a.epoch - 1 and e == langkah_per_epoch - 1)):
                if a.debug:                      # rata-rata bobot tiap K langkah, dan sekali di langkah terakhir agar semua node sama
                    tb = time.perf_counter()
                    w = rata_bobot(ukur=tunggu)
                    t_sink += time.perf_counter() - tb
                    t_salin += w[0]; t_tunggu += w[1]; t_ar += w[2]; t_balik += w[3]
                else:
                    rata_bobot()
        waktu_epoch.append(time.perf_counter() - t0)
        if a.debug:
            rincian.append((t_komp, t_sink, t_opt, t_salin, t_tunggu, t_ar, t_balik))
            print(f'[rank{rank}] epoch {ep}: {waktu_epoch[-1] * 1000:8.1f} ms | komputasi{"+all-reduce DDP" if pakai_ddp else ""} '
                  f'{t_komp * 1000:8.1f} | sinkron gradien {t_sink * 1000:8.1f} | optimizer {t_opt * 1000:6.1f}', flush=True)
    detik_latih_semua = sum(waktu_epoch)
    per_rank = None
    if a.debug:
        r = np.array(rincian[1:] if len(rincian) > 1 else rincian).sum(0)   # epoch 0 (pemanasan) dibuang
        print(f'[rank{rank}] RINGKAS: muat data {detik_muat_data:.2f} s | siap (impor+rendezvous+model) {detik_siap:.2f} s | '
              f'latih semua epoch {detik_latih_semua:.2f} s | tanpa epoch 0: komputasi {r[0]:.3f} s, sinkron {r[1]:.3f} s, optimizer {r[2]:.3f} s | '
              f'total proses {time.perf_counter() - t_proses0:.2f} s', flush=True)
        l1_param = float(sum(float(p.detach().float().abs().sum()) for p in model.parameters()))
        mine = dict(rank=rank, host=socket.gethostname(), perangkat=a.perangkat, l1_parameter=l1_param, komputasi=float(r[0]),
                    sinkron_total=float(r[1]), salin_ke_cpu=float(r[3]), tunggu_rank_lain=float(r[4]),
                    allreduce=float(r[5]), salin_ke_gpu=float(r[6]), optimizer=float(r[2]),
                    waktu_epoch_tanpa_pemanasan=float(sum(waktu_epoch[1:])) if len(waktu_epoch) > 1 else float(waktu_epoch[0]))
        if world > 1:
            per_rank = [None] * world
            dist.all_gather_object(per_rank, mine)
        else:
            per_rank = [mine]
        if rank == 0:
            for d in per_rank:
                tot = d['komputasi'] + d['sinkron_total'] + d['optimizer']
                print(f"  node {d['rank'] + 1} ({d['host']}, {d['perangkat']}): komputasi {d['komputasi']:.2f} s | "
                      f"salin ke CPU {d['salin_ke_cpu']:.2f} | tunggu rank lain {d['tunggu_rank_lain']:.2f} | "
                      f"all-reduce {d['allreduce']:.2f} | salin balik {d['salin_ke_gpu']:.2f} | optimizer {d['optimizer']:.2f} "
                      f"| komputasi {100 * d['komputasi'] / tot:.0f}% komunikasi {100 * (d['sinkron_total']) / tot:.0f}%", flush=True)

    if world > 1:
        waktu_t = torch.tensor(waktu_epoch)
        dist.all_reduce(waktu_t, op=dist.ReduceOp.MAX)   # waktu = proses paling lambat
        waktu_epoch = waktu_t.tolist()
    if rank == 0:
        inti = model
        with torch.no_grad():
            loss_latih = float(lossf(inti.eval()(Xl), yl))
        inti.train()
        norm_l2 = float(sum((p.detach().cpu().double() ** 2).sum() for p in inti.parameters()) ** 0.5)
        jumlah_param = float(sum(p.detach().cpu().double().abs().sum() for p in inti.parameters()))
        hasil = dict(tag=a.tag, model=a.model, lebar=a.lebar, kedalaman=a.kedalaman, n_param=n_param,
                     world=world, mode=(a.mode if world > 1 else 'tunggal'), perangkat=a.perangkat,
                     b_eff=a.b_eff, akumulasi=a.akumulasi, mikro_batch=m, epoch=a.epoch, lr=a.lr, seed=a.seed, thread=torch.get_num_threads(), debug=bool(a.debug), komunikasi_dtype=a.komunikasi_dtype, local_sgd=a.local_sgd, bucket_mb=a.bucket_mb,
                     langkah_per_epoch=langkah_per_epoch, n_fitur=len(fitur),
                     waktu_total=sum(waktu_epoch[1:]), waktu_epoch_median=float(np.median(waktu_epoch[1:])) if a.epoch > 1 else waktu_epoch[0],
                     detik_muat_data=detik_muat_data, detik_siap=detik_siap, detik_latih_semua=detik_latih_semua,
                     allreduce_ms=allreduce_ms, bytes_gradien=n_param * 4, loss_latih=loss_latih,
                     norm_l1_parameter=jumlah_param, norm_l2_parameter=norm_l2,
                     **({'rincian_komp': float(r[0]), 'rincian_sinkron': float(r[1]), 'rincian_opt': float(r[2]), 'per_rank': per_rank} if a.debug else {}),
                     **{f'uji_{k}': v for k, v in metrik(inti, Xu, yu_np).items()},
                     **{f'latih_{k}': v for k, v in metrik(inti, Xl, yl_np).items()})
        with open(a.keluaran, 'a') as f:
            f.write(json.dumps(hasil) + '\n')
        print(json.dumps({k: hasil[k] for k in ('model', 'lebar', 'world', 'b_eff', 'akumulasi', 'waktu_total', 'uji_accuracy', 'uji_f1')}))
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()

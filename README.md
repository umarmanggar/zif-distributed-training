# Seleksi ZIF dan Pelatihan Paralel Data pada Dua Node

Kode dan data penelitian tentang klasifikasi Zeolitic Imidazolate Framework (ZIF) berdasarkan konstanta Henry CO2, serta evaluasi pelatihan paralel data (MLP dan Tabular ResNet) pada klaster dua node dengan PyTorch dan Gloo.

## Struktur

```
notebooks/   alur pembentukan data ZIF
ddp/         skrip pelatihan dan peluncur eksperimen
data/zif/    data hasil seleksi, fitur, label, dan pembagian data
data/ddp/    log hasil eksperimen pelatihan (JSON Lines)
```

## Sumber Data Mentah

Struktur kristal dan muatan atom (DDEC6) berasal dari basis data QMOF versi relaxed structures, yang berisi 20.372 struktur hasil relaksasi DFT. Data mentah tidak disertakan di repositori ini dan harus diunduh dari sumber aslinya.

- Repositori QMOF: https://github.com/Andrew-S-Rosen/QMOF
- Arsip data: https://doi.org/10.6084/m9.figshare.13147324
- Publikasi: A. S. Rosen dkk., "Machine learning the quantum-chemical properties of metal-organic frameworks for accelerated materials discovery," Matter, vol. 4, no. 5, hlm. 1578-1597, 2021. https://doi.org/10.1016/j.matt.2021.02.015

Setelah diunduh, arahkan variabel path di notebook 01 sampai 03 ke folder QMOF tersebut.

## Pembentukan Data ZIF

Jalankan notebook berurutan. Variabel path di setiap notebook bernilai kosong dan perlu diisi sebelum dijalankan.

1. `01_seleksi_zif.ipynb`: seleksi 216 ZIF dari 20.372 struktur QMOF.
2. `02_kh_gt_216zif.ipynb`: konstanta Henry CO2 dengan gRASPA (Widom insertion), memerlukan GPU.
3. `03_fitur_216zif.ipynb`: ekstraksi fitur deskriptor, termasuk Zeo++.
4. `04_split_label_216zif.ipynb`: pembagian data latih dan uji (172 dan 44), ambang label dari median data latih, dan berkas `zif_data_siap.csv`.
5. `05_data_weak_scaling.ipynb`: replikasi data latih untuk percobaan weak scaling.

## Pelatihan Paralel

`train_ddp.py` melatih model dengan mode all-reduce tunggal, local SGD, atau DistributedDataParallel. Peluncur menjalankan `torch.distributed.run` pada node 0 dan node 1 melalui SSH. Direktori proyek dan data harus berada pada path yang sama di kedua node.

| Skrip | Fungsi | Hasil di data/ddp |
|---|---|---|
| `jalankan_variasi.py` | gradient accumulation, local SGD, DDP, dan rincian waktu | `perf_v2.jsonl`, `perf_v2_debug.jsonl` |
| `jalankan_proses.py` | strong dan weak scaling 1 sampai 16 proses | `perf_strong_cpu.jsonl`, `perf_weak_cpu.jsonl` |
| `jalankan_proses_debug.py` | rincian waktu untuk 1 sampai 16 proses | `debug_strong_cpu.jsonl`, `debug_weak_cpu.jsonl` |
| `jalankan_weak.py` | weak scaling pada MPS | `perf_weak_mps.jsonl` |
| `jalankan_eksperimen.py` | fungsi bantu yang diimpor oleh peluncur lain | |

`uji_kontrol.jsonl` berisi enam run uji kontrol.

Contoh:

```
python3 jalankan_variasi.py --data <DATA> --keluaran perf_v2.jsonl \
    --ip0 <IP_NODE_0> --ssh1 <USER>@<IP_NODE_1> \
    --ifname <ANTARMUKA> --dir <DIREKTORI_DDP> --tahap semua
```

Nilai dalam tanda kurung sudut diisi sesuai lingkungan masing-masing. Pilihan `--ifname` dapat dikosongkan bila antarmuka jaringan dipilih otomatis.

## Dependensi

```
pip install -r requirements.txt
```

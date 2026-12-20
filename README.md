# ZIF Screening and Data-Parallel Training on Two Nodes

Code and data for a study on classifying Zeolitic Imidazolate Frameworks (ZIFs) by their CO2 Henry coefficient, and on evaluating data-parallel training (MLP and Tabular ResNet) on a two-node cluster with PyTorch and Gloo.

## Structure

```
notebooks/   data pipeline for the ZIF dataset
ddp/         training script and experiment launchers
data/zif/    screening results, features, labels, and train/test split
data/ddp/    experiment logs (JSON Lines)
```

## Raw Data Source

Crystal structures and atomic charges (DDEC6) come from the relaxed-structure subset of the QMOF database, which contains 20,372 structures relaxed with DFT. The raw data are not included in this repository and must be downloaded from the original source.

- QMOF repository: https://github.com/Andrew-S-Rosen/QMOF
- Data archive: https://doi.org/10.6084/m9.figshare.13147324
- Publication: A. S. Rosen et al., "Machine learning the quantum-chemical properties of metal-organic frameworks for accelerated materials discovery," Matter, vol. 4, no. 5, pp. 1578-1597, 2021. https://doi.org/10.1016/j.matt.2021.02.015

After downloading, point the path variables in notebooks 01 to 03 to the QMOF folder.

## ZIF Dataset Pipeline

Run the notebooks in order. The path variables in each notebook are empty and must be filled in before running.

1. `01_seleksi_zif.ipynb`: selects 216 ZIFs from the 20,372 QMOF structures.
2. `02_kh_gt_216zif.ipynb`: computes the CO2 Henry coefficient with gRASPA (Widom insertion); requires a GPU.
3. `03_fitur_216zif.ipynb`: extracts the descriptor features, including Zeo++ geometry.
4. `04_split_label_216zif.ipynb`: splits the data into training and test sets (172 and 44), sets the label threshold to the training-set median, and writes `zif_data_siap.csv`.
5. `05_data_weak_scaling.ipynb`: replicates the training data for the weak-scaling experiments.

## Parallel Training

`train_ddp.py` trains the models with a single all-reduce per step, local SGD, or DistributedDataParallel. The launchers start `torch.distributed.run` on node 0 and node 1 over SSH. The project directory and data must be at the same path on both nodes.

| Script | Purpose | Output in data/ddp |
|---|---|---|
| `jalankan_variasi.py` | gradient accumulation, local SGD, DDP, and time breakdown | `perf_v2.jsonl`, `perf_v2_debug.jsonl` |
| `jalankan_proses.py` | strong and weak scaling with 1 to 16 processes | `perf_strong_cpu.jsonl`, `perf_weak_cpu.jsonl` |
| `jalankan_proses_debug.py` | time breakdown for 1 to 16 processes | `debug_strong_cpu.jsonl`, `debug_weak_cpu.jsonl` |
| `jalankan_weak.py` | weak scaling on MPS | `perf_weak_mps.jsonl` |
| `jalankan_eksperimen.py` | helper functions imported by the other launchers | |

`uji_kontrol.jsonl` contains the six control runs.

Example:

```
python3 jalankan_variasi.py --data <DATA> --keluaran perf_v2.jsonl \
    --ip0 <IP_NODE_0> --ssh1 <USER>@<IP_NODE_1> \
    --ifname <INTERFACE> --dir <DDP_DIRECTORY> --tahap semua
```

Replace the values in angle brackets to match your environment. The `--ifname` option can be left empty when the network interface is selected automatically.

Script names, command-line options, and log fields are in Indonesian (for example `--keluaran` is the output file and `--tahap` is the stage).

## Dependencies

```
pip install -r requirements.txt
```

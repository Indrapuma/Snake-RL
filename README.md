# Snake RL

Snake RL adalah implementasi game Snake dengan agen Deep Q-Learning yang dibuat mengikuti [PRD_Snake_RL.md](PRD_Snake_RL.md). Fokus project ini bukan hanya membuat AI bermain Snake, tapi juga menghasilkan visual training dan inference yang enak dipakai untuk konten pendek seperti TikTok, Reels, atau Shorts.

Project ini memakai Python, PyTorch, NumPy, dan `pygame-ce`. Walau package visual yang dipasang adalah `pygame-ce`, import di kode tetap memakai `pygame`.

## Tujuan project

- Membuat agen Snake yang belajar dari nol dengan Deep Q-Network.
- Menyediakan mode training cepat untuk eksperimen dan iterasi model.
- Menyediakan mode demo/inference untuk menampilkan hasil agent secara visual.
- Menyimpan artifact hasil training dan inference dalam format yang mudah dianalisis lagi.

## Fitur utama

- Environment Snake dengan grid 20x20 pixel per cell.
- Area permainan persegi agar gameplay lebih konsisten dan mudah dibaca.
- HUD yang menampilkan generation, score, best record, dan mode.
- Warna badan ular berbentuk gradient agar visual lebih menarik saat panjang bertambah.
- Overlay sparkline kecil untuk performa recent games.
- DQN dengan 11 input state, 1 hidden layer 256 unit, dan 3 output aksi.
- Replay memory untuk stabilitas training.
- Reward bawaan:
	- makan buah: `+10`
	- tabrakan: `-10`
	- langkah kosong: `-0.05`
- Penyimpanan model, metrik CSV/JSON, dan plot PNG untuk training maupun inference.

## Arsitektur RL

State terdiri dari 11 input:

- danger straight
- danger right
- danger left
- arah kiri
- arah kanan
- arah atas
- arah bawah
- makanan di kiri
- makanan di kanan
- makanan di atas
- makanan di bawah

Action space terdiri dari 3 aksi:

- `[1, 0, 0]` = lurus
- `[0, 1, 0]` = belok kanan
- `[0, 0, 1]` = belok kiri

Model yang dipakai:

- input: `11`
- hidden layer: `256`
- output: `3`
- loss: `MSELoss`
- optimizer: `Adam`

## Struktur project

```text
drl_snakes/
├─ artifacts/
├─ snake_rl/
│  ├─ __init__.py
│  ├─ agent.py
│  ├─ game.py
│  ├─ model.py
│  └─ reporting.py
├─ play.py
├─ train.py
├─ requirements.txt
├─ PRD_Snake_RL.md
└─ README.md
```

## Setup

1. Buat dan aktifkan virtual environment jika belum ada.
2. Install dependency.

```bash
python -m pip install -r requirements.txt
```

Dependency utama:

- `torch`
- `numpy`
- `pygame-ce`
- `matplotlib`

## Menjalankan training

Training default:

```bash
python train.py --episodes 200
```

Training dengan render aktif:

```bash
python train.py --episodes 200 --render
```

Contoh training dengan output artifact custom:

```bash
python train.py --episodes 300 ^
	--checkpoint artifacts/tiktok_best.pth ^
	--final-model artifacts/tiktok_final.pth ^
	--metrics-file artifacts/tiktok_training_metrics.csv ^
	--summary-file artifacts/tiktok_training_summary.json ^
	--plot-file artifacts/tiktok_training_metrics.png
```

Argumen penting di `train.py`:

- `--episodes`: jumlah episode training.
- `--render`: menampilkan training di window Pygame.
- `--training-fps`: FPS saat mode training.
- `--demo-fps`: FPS yang dipakai HUD saat playback mode demo.
- `--step-penalty`: penalti langkah kosong.
- `--gamma`: discount factor.
- `--learning-rate`: learning rate Adam.
- `--memory-size`: ukuran replay buffer.
- `--batch-size`: ukuran batch replay.
- `--checkpoint`: path model terbaik.
- `--final-model`: path model terakhir.
- `--metrics-file`: path CSV metrik training.
- `--summary-file`: path ringkasan JSON training.
- `--plot-file`: path plot PNG training.

## Menjalankan inference / demo

Demo default menggunakan model terbaik:

```bash
python play.py --games 5
```

Contoh demo dengan checkpoint custom:

```bash
python play.py --games 10 --checkpoint artifacts/tiktok_best.pth
```

Contoh demo dengan output inference custom:

```bash
python play.py --games 10 ^
	--checkpoint artifacts/tiktok_best.pth ^
	--metrics-file artifacts/tiktok_inference_metrics.csv ^
	--summary-file artifacts/tiktok_inference_summary.json ^
	--plot-file artifacts/tiktok_inference_metrics.png
```

Argumen penting di `play.py`:

- `--games`: jumlah game inference.
- `--demo-fps`: kecepatan playback demo.
- `--checkpoint`: checkpoint model yang akan dipakai.
- `--metrics-file`: path CSV inference.
- `--summary-file`: path JSON inference.
- `--plot-file`: path PNG plot inference.

## Artifact output

Artifact default hasil training:

- `artifacts/best_model.pth`
- `artifacts/final_model.pth`
- `artifacts/training_metrics.csv`
- `artifacts/training_summary.json`
- `artifacts/training_metrics.png`

Artifact default hasil inference:

- `artifacts/inference_metrics.csv`
- `artifacts/inference_summary.json`
- `artifacts/inference_metrics.png`

Isi file output secara umum:

- CSV: metrik per episode atau per game.
- JSON: ringkasan run dan path artifact.
- PNG: plot performa agar cepat dibaca tanpa buka CSV.
- PTH: bobot model PyTorch.

## Catatan implementasi

- Ular mati jika menabrak dinding atau tubuhnya sendiri.
- Area permainan saat ini berbentuk persegi.
- Window total tetap lebih tinggi dari board jika HUD aktif, karena HUD digambar di bagian atas.
- Untuk Python versi baru di Windows, `pygame-ce` lebih aman dipakai dibanding package `pygame` klasik.

## Workflow yang direkomendasikan

1. Jalankan training tanpa render untuk iterasi cepat.
2. Cek `artifacts/training_metrics.png` untuk melihat trend performa dan loss.
3. Jalankan `play.py` memakai checkpoint terbaik.
4. Cek `artifacts/inference_metrics.png` untuk melihat kestabilan hasil inference.

## Status saat ini

Baseline project sudah mencakup:

- environment Snake
- agent DQN
- training loop
- demo loop
- export metrics dan plot

Yang belum otomatis ada saat ini:

- export video gameplay ke MP4
- hyperparameter search
- training multi-agent atau parallel environment

## Referensi

- PRD utama ada di [PRD_Snake_RL.md](PRD_Snake_RL.md)
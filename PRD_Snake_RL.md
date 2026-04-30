# PRD: AI Snake - Reinforcement Learning for Social Media Content

## 1. Project Information
* **Project Name:** Snake-RL (TikTok Edition)
* **Developer:** [Your Name/Brand]
* **Version:** 1.0
* **Tech Stack:** Python, PyTorch, Pygame, NumPy

## 2. Objective
Membangun agen AI (Snake) yang belajar bermain dari nol menggunakan *Deep Q-Learning*. Tujuan utamanya adalah menghasilkan visualisasi proses belajar (dari bodoh ke jenius) yang menarik untuk dijadikan konten video pendek (TikTok/Reels/Shorts).

## 3. Core Features
### A. Environment (The Game)
* **Grid System:** 20x20 pixel per cell.
* **Speed:** Kecepatan game dapat diatur (Training mode: ultra fast, Demo mode: normal).
* **Score Tracking:** Mencatat skor tertinggi (Record) per sesi.

### B. The Brain (AI/RL)
* **Algorithm:** Deep Q-Network (DQN).
* **State (11 Inputs):**
    * Bahaya (Depan, Kanan, Kiri) - Boolean.
    * Arah Gerakan (L, R, U, D) - One-hot encoded.
    * Posisi Makanan (Kiri, Kanan, Atas, Bawah) - Boolean.
* **Actions (3 Outputs):** [Lurus, Belok Kanan, Belok Kiri].
* **Reward System:**
    * Makan Buah: +10
    * Tabrakan (Game Over): -10
    * Langkah Kosong: 0 (atau -0.1 untuk efisiensi).

### C. Visuals for Content
* **HUD (Heads-up Display):** Menampilkan `Generation`, `Score`, dan `Best Record` di layar.
* **Tail Color:** Gradasi warna untuk menunjukkan panjang ular agar terlihat estetik saat penuh.
* **Overlay Training:** Grafik kecil di pojok yang menunjukkan kurva performa (opsional).

## 4. Technical Requirements
| Requirement | Specification |
| :--- | :--- |
| **Neural Network** | Linear Layer (Input: 11, Hidden: 256, Output: 3) |
| **Loss Function** | Mean Squared Error (MSE) |
| **Optimizer** | Adam Optimizer |
| **Experience Replay** | Memory buffer untuk menyimpan langkah sebelumnya agar belajar lebih stabil |

## 5. Content Strategy (TikTok Roadmap)
1.  **Hook (0-3s):** Tampilkan ular yang sangat bodoh vs ular yang sangat jago (side-by-side).
2.  **Narrative (3-15s):** Jelaskan bahwa "Ular ini belajar sendiri" menggunakan Neural Network.
3.  **Climax (15-50s):** Timelaps proses training (Gen 1, Gen 50, Gen 100).
4.  **CTA (50-60s):** Tanya penonton: "Game apa lagi yang harus saya ajarkan ke AI ini?"

## 6. Success Metrics
* Agen mampu mencapai skor >50 secara konsisten pada Generasi ke-80.
* Visualisasi game cukup jelas untuk dibaca di layar HP (portrait mode).

---
*Generated for: Python RL TikTok Project*

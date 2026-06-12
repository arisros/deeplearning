# Design Spec — Presentasi UTS Deep Learning

Spesifikasi visual untuk `slides/index.html` (reveal.js). Terinspirasi estetika
**zkpass.org**: gelap, modern, teknikal, dengan aksen hijau-lime neon dan glow halus.

## Mood
Dark, clean, "crypto/zero-knowledge tech". Banyak ruang kosong (negative space),
tipografi grotesk tebal, angka & istilah teknis memakai font mono, aksen neon untuk highlight.

## Color tokens
| Token | Hex | Pemakaian |
|-------|-----|-----------|
| `--bg`         | `#0A0B0A` | latar utama (near-black) |
| `--bg-soft`    | `#111311` | panel/kartu |
| `--surface`    | `rgba(255,255,255,.04)` | glassmorphism card fill |
| `--border`     | `rgba(255,255,255,.10)` | garis tepi kartu |
| `--text`       | `#EDEFEA` | teks utama |
| `--muted`      | `#9AA29A` | teks sekunder |
| `--accent`     | `#CDFB45` | aksen utama (lime/chartreuse) |
| `--accent-2`   | `#7CF6C3` | aksen sekunder (mint) |
| `--accent-glow`| `rgba(205,251,69,.25)` | radial glow di belakang hero |

## Typography
- **Heading/body:** `Space Grotesk` (Google Fonts), fallback `Inter`, sans-serif.
- **Mono (angka, kode, NIM, rumus inline):** `JetBrains Mono`, fallback `monospace`.
- Skala: H1 hero ~64px/700, judul slide ~40px/600, body ~22px, caption ~16px muted.
- Letter-spacing rapat pada heading besar (`-0.02em`), uppercase + tracking lebar untuk label kecil (eyebrow).

## Komponen
- **Hero**: judul besar, eyebrow uppercase ber-aksen, radial glow `--accent-glow` di belakang,
  identitas (Nama/NIM) dalam mono.
- **Card / glass panel**: `--surface` fill, `--border`, radius 16px, padding 24px,
  subtle backdrop-blur. Dipakai untuk bungkus poin, tabel, gambar.
- **Chip / badge**: pill kecil, border `--accent`, teks `--accent`, mono uppercase (mis. "SOAL 1").
- **Aksen garis**: garis pendek 3px `--accent` sebagai pemisah/underline judul.
- **Gambar plot**: dibingkai card, radius 12px, dengan caption mono muted.
- **Kode**: blok mono, latar `--bg-soft`, aksen sintaks minimal.
- **Rumus**: KaTeX (auto-render via CDN), warna `--text`, simbol penting di-aksen.

## Layout
- reveal.js, rasio 16:9, padding aman ~64px.
- Transisi `slide`/`fade` halus. Progress bar & kontrol ber-warna `--accent`.
- Maks ~5 baris poin per slide; utamakan visual (plot, diagram, angka besar).

## Aset
- Plot dari `../outputs/*.png` (soal1_error, soal2_error, soal4_regresi, soal5_training).
- Font & reveal.js & KaTeX via CDN (jsdelivr/cdnjs) — butuh internet saat demo.

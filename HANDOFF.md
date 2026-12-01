# EECS 700 Final: Handoff

Lightweight face recognition: every image becomes a binary template, compared with Hamming distance. Deadline: **Dec 3, 2026**. Status as of **Nov 30, 2026**.

## Status

| Piece | State |
|---|---|
| Environment (venv, insightface, models) | Done |
| Smoke test (`smoketest.py`) | Passed |
| Task 1: binary templates (`templates.py`) | Done and run |
| Tasks 2-6 (score matrix, d', CMC, ROC, Q7) | Not started |
| Bonus (improve weakest Q7 condition, delta d' > 1.5) | Not started |
| Slides (.pptx and PDF) | Not started |

## Approach

- **Model:** ArcFace via InsightFace (`buffalo_l`, `w600k_r50`), CPU only. It gives a 512-d L2-normalized float embedding, so a separate binarization step is needed.
- **Binarization:** random projection (SimHash). Multiply the embedding by a fixed Gaussian matrix `R` (512 x 2048, seed 42) and take the sign, giving 2048 bits. The same `R` is used for gallery and probes. The fraction of differing bits approximates angle/pi, so Hamming distance tracks cosine distance.
- **Detection fallback** (in `get_embedding`): normal detection, then pad the image and retry, then feed the whole image resized to 112x112 straight to the recognition net. The largest face is used when several are found.

## Files

| File | Purpose |
|---|---|
| `templates.py` | Task 1 pipeline. Embeds images, binarizes them, writes the CSVs |
| `smoketest.py` | Sanity check on the 5 `subject001` images |
| `check_emb.py` | Checks embeddings are finite and unit length, and that float32/float64 bits agree |
| `GallerySet/`, `ProbeSet/` | Images (`<subject>/<subject>_img<N>.jpg`) |
| `outputs/` | Generated: `gallery_emb.npy`, `probe_emb.npy`, `GallerySet_binary.csv`, `ProbeSet_binary.csv` |

## How to run

From the project root:

```bash
source .venv/bin/activate
python -W ignore templates.py     # 15-40 min on CPU; writes to outputs/
```

- Dependencies: `insightface onnxruntime opencv-python numpy pandas matplotlib` (also listed in `readme`). The venv was built on Python 3.9.6, arm64 macOS.
- `-W ignore` hides a harmless urllib3 SSL warning.
- The `buffalo_l` models download automatically to `~/.insightface/models/` on first use (needs internet once).
- `.venv/` is not in `.gitignore` yet. Don't `git add .` until it is.

## Task 1 results

- Gallery detection: 986 `detected`, 8 `padded`, 0 `whole_image`.
- Probe detection: 3197 `detected`, 3 `padded`, 0 `whole_image`.
- Embeddings: all finite, norms 1.0 to within 1e-7.
- Float32 vs float64 projection gives identical bits for the gallery and differs in 1 of 6,553,600 probe bits (negligible).
- The `RuntimeWarning: divide by zero / overflow / invalid value encountered in matmul` messages are a known false alarm from numpy on Apple Silicon. They also fire in float64, and the data is clean. Ignore them.

CSV format: columns `id, subject, sample, b0 ... b2047`, rows sorted by filename. Labels are parsed from the filename (`subject001_img3` -> subject `subject001`, sample `img3`) and never renumbered.

## Open issues

1. **Probe count mismatch.** The assignment says 3,976 probes (994 x 4). `ProbeSet/` has **3,200** (subjects 001-800 only). Subjects 801-994 have gallery images but no probes. Find out whether the RAR was truncated or the data really is like this. If it stays, the score matrix is 3,200 x 994, each Q7 condition is 800 x 994 (not 994 x 994), and the slides must say so.
2. **CSV shapes not yet verified.** Expected: gallery 994 rows x 2051 columns, probe 3200 rows x 2051 columns. Spot-check the first rows' labels too.
3. **Untracked files.** `templates.py`, `smoketest.py`, `check_emb.py`, `HANDOFF.md` and `outputs/` have not been committed.

## Next steps (plan)

Load the cached `.npy` embeddings or the CSVs. Never re-run the model.

- **Score matrix** `A` (probes x gallery), normalized Hamming via matrix multiply: `A = (P @ (1-G).T + (1-P) @ G.T) / B`. No loops.
- **Genuine/impostor split:** `mask = probe_subject[:,None] == gallery_subject[None,:]`. Plot both histograms with `density=True` on the same axes.
- **d':** `|mu_g - mu_i| / sqrt((var_g + var_i) / 2)`.
- **CMC:** rank = 1 + number of gallery entries strictly closer than the true match; `cmc[k] = mean(rank <= k)`. Report rank-1 and the lowest rank where the curve hits its maximum.
- **ROC (FAR vs FRR) and EER:** sweep a threshold; EER is where `|FAR - FRR|` is smallest.
- **Q7:** subset probe rows by sample label (`img2` noisy, `img3` profile, `img4` blurred, `img5` occluded), reuse the same functions, tabulate the four d' values. Profile (`img3`) is the expected weakest condition.
- **Bonus ideas, in order:** horizontal-flip test-time augmentation (average embeddings of the image and its mirror), a longer code (B = 4096), fusing a second model's bits. Keep the Q7 baseline fixed and submit the bonus as a separate variant with its own CSVs.
- **Q1 alternative model:** run a second model (e.g. facenet-pytorch InceptionResnetV1) through the same pipeline and report its d' for comparison.
- **Slides:** Q0-Q7 plus a PDF export. Q1 and Q2 need labeled raw and binary snippets for the first 5 gallery subjects and their 4 probes each (25 images).
- **Final check:** delete `outputs/`, rerun everything from scratch, and confirm the numbers match the slides. The graded .py must be a runnable full pipeline with dependency/path/run instructions.

## Scoring notes

- Q6 (15 of 20 points) depends on d' alone: <2 -> 5, 2-4 -> 9, 4-6 -> 12, 6-7.6 -> 14, >=7.6 -> 15. Reference d' is 7.6.
- Deliverables (unzipped, no late submissions): .pptx, runnable .py, the two CSVs as separate files, PDF export of the slides.

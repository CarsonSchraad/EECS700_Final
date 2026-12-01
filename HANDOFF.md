# EECS 700 Final: Handoff

Lightweight face recognition: every image becomes a binary template, compared with Hamming distance. Deadline: **Dec 3, 2026**. Status as of **Nov 30, 2026**.

## Status

| Piece | State |
|---|---|
| Environment (venv, insightface, models) | Done on macOS. **Not set up on the Windows machine** (see How to run) |
| Smoke test (`smoketest.py`) | Passed |
| Task 1: binary templates (`templates.py`) | Done, run, committed |
| Tasks 2-6 + Q7 (`evaluate.py`) | Done and run. **Not committed yet** |
| Bonus (improve weakest Q7 condition, delta d' > 1.5) | Not started |
| Q1 alternative model | Not started |
| Slides (.pptx and PDF) | Not started |

## Approach

- **Model:** ArcFace via InsightFace (`buffalo_l`, `w600k_r50`), CPU only. It gives a 512-d L2-normalized float embedding, so a separate binarization step is needed.
- **Binarization:** random projection (SimHash). Multiply the embedding by a fixed Gaussian matrix `R` (512 x 2048, seed 42) and take the sign, giving 2048 bits. The same `R` is used for gallery and probes. The fraction of differing bits approximates angle/pi, so Hamming distance tracks cosine distance.
- **Detection fallback** (in `get_embedding`): normal detection, then pad the image and retry, then feed the whole image resized to 112x112 straight to the recognition net. The largest face is used when several are found.
- **Evaluation** (`evaluate.py`): reads only the two CSVs, so it never touches the model.
  - Score matrix: `A = (P @ (1-G).T + (1-P) @ G.T) / B`, normalized Hamming distance computed with matrix multiplies (no loops).
  - Genuine vs impostor: a probe/gallery pair is genuine when the subject labels match.
  - CMC: rank = 1 + the number of gallery entries strictly closer than the true match, so ties count in our favor.
  - ROC/EER: sweeps every threshold k/2048, which is exact because every distance is a multiple of 1/2048. A pair is accepted when distance <= threshold, and the EER is taken where `|FAR - FRR|` is smallest.
  - Q7: the same functions run on the probe rows for each sample label.

## Files

| File | Purpose |
|---|---|
| `templates.py` | Task 1 pipeline. Embeds images, binarizes them, writes the CSVs and the `.npy` embeddings |
| `evaluate.py` | Tasks 2-6 + Q7. Score matrix, histograms, d', CMC, ROC/EER, per-condition results |
| `smoketest.py` | Sanity check on the 5 `subject001` images |
| `check_emb.py` | Checks embeddings are finite and unit length, and that float32/float64 bits agree |
| `GallerySet/`, `ProbeSet/` | Images (`<subject>/<subject>_img<N>.jpg`) |
| `outputs/` | Generated: `gallery_emb.npy`, `probe_emb.npy`, `GallerySet_binary.csv`, `ProbeSet_binary.csv`, `score_matrix.npy`, `results.txt`, `figures/` |
| `outputs/figures/` | `hist_all.png`, `hist_{noisy,profile,blurred,occluded}.png`, `cmc.png`, `roc.png` (log-log) |

## How to run

From the project root:

```bash
python -W ignore templates.py     # Task 1: 15-40 min on CPU; needs insightface + onnxruntime
python evaluate.py                # Tasks 2-6 + Q7: ~7 s; needs only numpy, pandas, matplotlib
```

- Dependencies: `insightface onnxruntime opencv-python numpy pandas matplotlib` (also listed in `readme`).
- **There are two machines.** The original venv was Python 3.9.6 on arm64 macOS (`source .venv/bin/activate`). Work is now also happening on a Windows machine with system Python 3.10.11, which has numpy 1.26.4, pandas 1.5.3 and matplotlib 3.8.4 but **not** insightface or onnxruntime. Install those before running anything that re-embeds images (the bonus, Q1, or the final from-scratch check).
- `-W ignore` hides a harmless urllib3 SSL warning (macOS).
- The `buffalo_l` models download automatically to `~/.insightface/models/` on first use (needs internet once).

## Task 1 results

- Gallery detection: 986 `detected`, 8 `padded`, 0 `whole_image`.
- Probe detection: 3197 `detected`, 3 `padded`, 0 `whole_image`.
- Embeddings: all finite, norms 1.0 to within 1e-7.
- Float32 vs float64 projection gives identical bits for the gallery and differs in 1 of 6,553,600 probe bits (negligible).
- CSV shapes verified: gallery 994 x 2051, probe 3200 x 2051. The first rows' labels match their filenames.
- The `RuntimeWarning: divide by zero / overflow / invalid value encountered in matmul` messages are a known false alarm from numpy on Apple Silicon. They also fire in float64, and the data is clean. Ignore them.

CSV format: columns `id, subject, sample, b0 ... b2047`, rows sorted by filename. Labels are parsed from the filename (`subject001_img3` -> subject `subject001`, sample `img3`) and never renumbered.

## Tasks 2-6 + Q7 results (baseline, 2048 bits)

Score matrix: 3200 probes x 994 gallery (3,200 genuine scores, 3,177,600 impostor scores).

| Probes | d' | EER | Rank-1 | Genuine mean | Impostor mean |
|---|---|---|---|---|---|
| **All** | **7.506** | 1.57e-6 | 1.0000 | 0.1365 | 0.4968 |
| noisy (img2) | 10.730 | 1.26e-6 | 1.0000 | 0.1451 | 0.4965 |
| **profile (img3)** | **8.102** (weakest) | 1.89e-6 | 1.0000 | 0.2194 | 0.4972 |
| blurred (img4) | 19.042 | 0 | 1.0000 | 0.0918 | 0.4971 |
| occluded (img5) | 13.267 | 0 | 1.0000 | 0.0896 | 0.4966 |

- **The overall d' (7.506) is just below the 7.6 reference.** That puts Q6 in the 6-7.6 band, worth 14 of 15 points.
- The overall d' is lower than every individual condition's because the profile probes form a second genuine mode around 0.22 (visible in `hist_all.png`). Pooling the conditions widens the genuine variance. This is worth explaining on a slide.
- The CMC curve reaches 100% at rank 1 for every condition.
- The genuine and impostor distributions barely overlap: max genuine 0.3457 vs min impostor 0.2559. That is why the EER is about 1e-6 rather than 0. Blurred and occluded have no overlap at all (EER 0), so they don't appear on the log-log ROC plot.
- The vectorized score matrix was checked against a direct bit count on 2,000 random pairs and matched exactly.

## Open issues

1. **Probe count mismatch.** The assignment says 3,976 probes (994 x 4). `ProbeSet/` has **3,200** (subjects 001-800 only). Subjects 801-994 have gallery images but no probes. Find out whether the RAR was truncated or the data really is like this. For now the score matrix is 3200 x 994 and each Q7 condition is 800 x 994. The slides must say so.
2. **Uncommitted work.** `evaluate.py`, `outputs/results.txt`, `outputs/figures/` and this file are not committed yet.
3. **`outputs/score_matrix.npy`** (~12 MB) is not a deliverable. Add it to `.gitignore` before committing. `.gitignore` currently lists only `.DS_Store`; add `.venv/` too before any `git add .`.

## Next steps (plan)

1. **Bonus / Q6 push:** horizontal-flip test-time augmentation (average the embeddings of the image and its mirror, then re-normalize). It targets profile (img3) and may lift the overall d' past 7.6. Needs insightface installed on Windows and a full re-embed (15-40 min on CPU). Keep the Q7 baseline fixed and submit the bonus as a separate variant with its own CSVs. If flipping isn't enough, try a longer code (B = 4096), then fusing a second model's bits.
2. **Q1 alternative model:** run a second model (e.g. facenet-pytorch InceptionResnetV1) through the same pipeline and report its d' for comparison.
3. **Slides:** Q0-Q7 plus a PDF export. Q1 and Q2 need labeled raw and binary snippets for the first 5 gallery subjects and their 4 probes each (25 images). Use the figures in `outputs/figures/` and the table above.
4. **Final check:** delete `outputs/`, rerun `templates.py` then `evaluate.py` from scratch, and confirm the numbers match the slides. The graded .py must be a runnable full pipeline with dependency/path/run instructions. Consider a single entry point that runs both steps.

## Scoring notes

- Q6 (15 of 20 points) depends on d' alone: <2 -> 5, 2-4 -> 9, 4-6 -> 12, 6-7.6 -> 14, >=7.6 -> 15. Reference d' is 7.6. **Current d': 7.506.**
- Deliverables (unzipped, no late submissions): .pptx, runnable .py, the two CSVs as separate files, PDF export of the slides.

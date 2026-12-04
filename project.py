"""
Dependencies:
    pip install insightface onnxruntime opencv-python numpy pandas matplotlib

Dataset paths (expected in the working directory):
    GallerySet/<subject>/<subject>_img1.jpg         (994 gallery images)
    ProbeSet/<subject>/<subject>_img{2,3,4,5}.jpg   (3,976 probe images)

Execution:
    python project.py
    (First run downloads the antelopev2 model pack to ~/.insightface/models/.)

Outputs (written to outputs/):
    GallerySet_binary.csv, ProbeSet_binary.csv
    gallery_emb.npy, probe_emb.npy
    score_matrix.npy, score_matrix_{noisy,profile,blurred,occluded}.npy
    results.txt, Q1.txt, Q2.txt
    figures/{hist_all,hist_noisy,hist_profile,hist_blurred,hist_occluded,cmc,roc}.png
"""

# Task 1: generate binary face templates (image -> ArcFace embedding -> bits -> CSV)
import glob, os, shutil
import cv2
import numpy as np
import pandas as pd
from insightface.app import FaceAnalysis
from insightface.utils import ensure_available

GALLERY_DIR = "GallerySet"
PROBE_DIR = "ProbeSet"
N_BITS = 2048 #template length
SEED = 42 #fixed seed for reproducibility

# ---- find images ----
def list_images(path):
    # sort by filename so row order is identical on every machine
    paths = sorted(glob.glob(os.path.join(path, "*", "*.jpg")), key=lambda p: os.path.basename(p))
    return paths


# ---- labels ----
# parse image label from path
def parse_label(path):
    stem = os.path.splitext(os.path.basename(path))[0] #format --> "subject001_img3"
    subject, sample = stem.split("_") # format--> "subject--1", "img3"
    return stem, subject, sample

# ---- image -> 512-d embedding ----
def get_embedding(app, img):
    # attempt normal detection first
    faces = app.get(img)
    if faces:
        # keep the largest face if several are found
        face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
        return face.normed_embedding, "detected"
    pad = max(img.shape[:2]) // 2
    # pad image if no face found
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    faces = app.get(padded)
    if faces:
        face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
        return face.normed_embedding, "padded"
    # fallback to whole image
    crop = cv2.resize(img, (112, 112))
    feat = app.models["recognition"].get_feat(crop).flatten()
    return feat / np.linalg.norm(feat), "whole_image" # normalize to length 1

# ---- embed a whole folder ----
def embed_folder(app, root, limit=None):
    paths = list_images(root)
    if limit:
        paths = paths[:limit]  # limit is for quick tests
    ids, subjects, samples, embs, how = [], [], [], [], []  # parallel lists, one entry per image
    for i, p in enumerate(paths):
        img = cv2.imread(p)
        emb, method = get_embedding(app, img)
        stem, subj, samp = parse_label(p)
        ids.append(stem); subjects.append(subj); samples.append(samp); embs.append(emb); how.append(method)
        if i % 100 == 0:
            print(f"{root}: {i}/{len(paths)}")
    return ids, subjects, samples, np.array(embs, dtype=np.float32), how

# ---- floats -> bits ----
def make_projection(dim=512, n_bits=N_BITS, seed=SEED):
    # random 512 x 2048 matrix; create once and reuse for gallery AND probes
    rng = np.random.RandomState(seed)
    return rng.standard_normal((dim, n_bits)).astype(np.float32)

def binarize(embs, R):
    # each bit = which side of a random hyperplane the embedding falls on
    return (embs @ R > 0).astype(np.uint8)

# ---- save CSV ----
def save_csv(path, ids, subjects, samples, bits):
    df = pd.DataFrame(bits, columns=[f"b{i}" for i in range(bits.shape[1])])
    # inserted at column 0, so final order is id | subject | sample | b0...
    df.insert(0, "sample", samples)
    df.insert(0, "subject", subjects)
    df.insert(0, "id", ids)
    df.to_csv(path, index=False)

# Tasks 2-6 + Q7: score matrix, genuine/impostor histograms, d', CMC, ROC/EER, per-condition d'
#
# Input:  outputs/GallerySet_binary.csv, outputs/ProbeSet_binary.csv 
# Output: outputs/figures/*.png, outputs/results.txt
# Run:    python evaluate.py        (needs numpy, pandas, matplotlib; ~1 min, no model needed)
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # write PNGs without needing a display
import matplotlib.pyplot as plt

OUT_DIR = "outputs"
FIG_DIR = os.path.join(OUT_DIR, "figures")
CONDITIONS = {"img2": "noisy", "img3": "profile", "img4": "blurred", "img5": "occluded"}


# ---- load templates ----
def load_templates(path):
    df = pd.read_csv(path)
    bits = df.filter(regex=r"^b\d+$").to_numpy(dtype=np.float32)  # b0..b2047, kept in column order
    return df["id"].to_numpy(), df["subject"].to_numpy(), df["sample"].to_numpy(), bits


# ---- Task 2: score matrix (normalized Hamming distance, probes x gallery) ----
def hamming_matrix(P, G):
    # bits differ where (p=1, g=0) or (p=0, g=1); two matrix multiplies count both cases at once
    return (P @ (1 - G).T + (1 - P) @ G.T) / P.shape[1]


# ---- Task 3: genuine / impostor split ----
def split_scores(A, probe_subj, gallery_subj):
    mask = probe_subj[:, None] == gallery_subj[None, :]  # True where probe and gallery are the same person
    return A[mask], A[~mask]


# ---- Task 4: d' (decidability) ----
def d_prime(gen, imp):
    return abs(gen.mean() - imp.mean()) / np.sqrt((gen.var() + imp.var()) / 2)


# ---- Task 5: CMC ----
def cmc_curve(A, probe_subj, gallery_subj):
    # column index of each probe's true gallery match
    col = {s: j for j, s in enumerate(gallery_subj)}
    true_idx = np.array([col[s] for s in probe_subj])
    true_score = A[np.arange(len(A)), true_idx]
    # rank = 1 + number of gallery entries strictly closer than the true match (ties count in our favor)
    ranks = 1 + (A < true_score[:, None]).sum(axis=1)
    ks = np.arange(1, A.shape[1] + 1)
    cmc = (ranks[:, None] <= ks[None, :]).mean(axis=0)
    return ks, cmc


# ---- Task 6: ROC (FAR vs FRR) and EER ----
def roc_curve(gen, imp, n_bits):
    # distances are multiples of 1/n_bits, so sweeping every such threshold is exact
    thr = np.arange(n_bits + 1) / n_bits
    gen_s, imp_s = np.sort(gen), np.sort(imp)
    # accept when distance <= threshold
    far = np.searchsorted(imp_s, thr, side="right") / len(imp_s)      # impostors wrongly accepted
    frr = 1 - np.searchsorted(gen_s, thr, side="right") / len(gen_s)  # genuines wrongly rejected
    i = np.argmin(np.abs(far - frr))
    return thr, far, frr, (far[i] + frr[i]) / 2, thr[i]


# ---- one full evaluation (used for all probes and for each Q7 condition) ----
def evaluate(A, probe_subj, gallery_subj, n_bits):
    gen, imp = split_scores(A, probe_subj, gallery_subj)
    ks, cmc = cmc_curve(A, probe_subj, gallery_subj)
    thr, far, frr, eer, eer_thr = roc_curve(gen, imp, n_bits)
    return {
        "gen": gen, "imp": imp, "ks": ks, "cmc": cmc, "far": far, "frr": frr,
        "d_prime": d_prime(gen, imp), "eer": eer, "eer_thr": eer_thr,
        "rank1": cmc[0],
        "rank_at_max": int(ks[np.argmax(cmc >= cmc.max())]),  # lowest rank where CMC hits its maximum
        "cmc_max": cmc.max(),
    }


# ---- plots ----
def plot_hist(r, title, path):
    plt.figure(figsize=(7, 4.5))
    bins = np.linspace(0, 1, 201)
    plt.hist(r["imp"], bins=bins, density=True, alpha=0.6, label=f"Impostor (n={len(r['imp']):,})")
    plt.hist(r["gen"], bins=bins, density=True, alpha=0.6, label=f"Genuine (n={len(r['gen']):,})")
    plt.xlabel("Normalized Hamming distance")
    plt.ylabel("Density")
    plt.title(f"{title}  (d' = {r['d_prime']:.3f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_cmc(results, path):
    plt.figure(figsize=(7, 4.5))
    for name, r in results.items():
        plt.plot(r["ks"], r["cmc"], label=f"{name} (rank-1 = {r['rank1']:.4f})")
    plt.xscale("log")
    plt.xlabel("Rank")
    plt.ylabel("Identification rate")
    plt.title("CMC curve")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_roc(results, path):
    floor = 1e-7  # display floor so zero-rate segments (FAR=0 or FRR=0) remain visible on log-log axes
    plt.figure(figsize=(7, 4.5))
    for name, r in results.items():
        far_plot = np.clip(r["far"], floor, 1.0)
        frr_plot = np.clip(r["frr"], floor, 1.0)
        plt.plot(far_plot, frr_plot, label=f"{name} (EER = {r['eer']:.2e})")
    plt.plot([5e-8, 1], [5e-8, 1], "k--", lw=0.8, label="FAR = FRR")
    plt.axhline(floor, color="gray", ls=":", lw=0.7, alpha=0.6)
    plt.axvline(floor, color="gray", ls=":", lw=0.7, alpha=0.6)
    plt.text(1e-3, 1.4e-7, "0-error floor (1e-7)", fontsize=8, color="gray")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlim(5e-8, 1)
    plt.ylim(5e-8, 1)
    plt.xlabel("False Accept Rate (FAR)")
    plt.ylabel("False Reject Rate (FRR)")
    plt.title("ROC curve (FAR vs FRR)")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def summary_line(name, r):
    return (f"{name:<22} d'={r['d_prime']:7.3f}  EER={r['eer']:.2e} @ thr={r['eer_thr']:.4f}  "
            f"rank-1={r['rank1']:.4f}  max CMC={r['cmc_max']:.4f} at rank {r['rank_at_max']}  "
            f"genuine mean={r['gen'].mean():.4f}  impostor mean={r['imp'].mean():.4f}")




# ---- main ----
if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)

    model_name = "antelopev2"
    model_dir = ensure_available("models", model_name)
    nested = os.path.join(model_dir, model_name)
    if os.path.isdir(nested):  # flatten double-nested archive layout on fresh machines
        for f in glob.glob(os.path.join(nested, "*.onnx")):
            shutil.move(f, os.path.join(model_dir, os.path.basename(f)))
        if not os.listdir(nested):
            os.rmdir(nested)

    app = FaceAnalysis(
        name=model_name,
        providers=["CPUExecutionProvider"],
        allowed_modules=["detection", "recognition"],
    )
    app.prepare(ctx_id=-1, det_size=(640, 640))  # -1 = CPU

    R = make_projection()

    # g / p = (ids, subjects, samples, embeddings, methods)
    g = embed_folder(app, GALLERY_DIR)
    p = embed_folder(app, PROBE_DIR)

    # cache embeddings so we don't have to re-run the model
    np.save("outputs/gallery_emb.npy", g[3])
    np.save("outputs/probe_emb.npy", p[3])

    # filenames required by the assignment
    save_csv("outputs/GallerySet_binary.csv", g[0], g[1], g[2], binarize(g[3], R))
    save_csv("outputs/ProbeSet_binary.csv", p[0], p[1], p[2], binarize(p[3], R))

    # how many images used each detection method
    for name, d in [("gallery", g), ("probe", p)]:
        print(name, pd.Series(d[4]).value_counts().to_dict())

    os.makedirs(FIG_DIR, exist_ok=True)

    _, g_subj, _, G = load_templates(os.path.join(OUT_DIR, "GallerySet_binary.csv"))
    _, p_subj, p_samp, P = load_templates(os.path.join(OUT_DIR, "ProbeSet_binary.csv"))
    n_bits = G.shape[1]
    print(f"gallery {G.shape}, probes {P.shape}, {n_bits} bits")

    A = hamming_matrix(P, G)
    print(f"score matrix {A.shape}")
    np.save(os.path.join(OUT_DIR, "score_matrix.npy"), A)

    # all probes
    results = {"All probes": evaluate(A, p_subj, g_subj, n_bits)}
    plot_hist(results["All probes"], "Genuine vs impostor (all probes)", os.path.join(FIG_DIR, "hist_all.png"))

    # Q7: same evaluation on each probe condition
    for samp, cond in CONDITIONS.items():
        rows = p_samp == samp
        name = f"{cond} ({samp})"
        results[name] = evaluate(A[rows], p_subj[rows], g_subj, n_bits)
        plot_hist(results[name], f"Genuine vs impostor: {cond}", os.path.join(FIG_DIR, f"hist_{cond}.png"))

    plot_cmc(results, os.path.join(FIG_DIR, "cmc.png"))
    plot_roc(results, os.path.join(FIG_DIR, "roc.png"))

    lines = [f"Score matrix: {A.shape[0]} probes x {A.shape[1]} gallery, {n_bits}-bit templates", ""]
    lines += [summary_line(name, r) for name, r in results.items()]
    q7 = {name: r["d_prime"] for name, r in results.items() if name != "All probes"}
    lines += ["", f"Weakest Q7 condition: {min(q7, key=q7.get)}"]
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(OUT_DIR, "results.txt"), "w") as f:
        f.write(text + "\n")

    with open("outputs/Q1.txt", "w") as f:
        for csv_p, npy_p, n in [
            ("outputs/GallerySet_binary.csv", "outputs/gallery_emb.npy", 5),
            ("outputs/ProbeSet_binary.csv", "outputs/probe_emb.npy", 20),
        ]:
            ids = pd.read_csv(csv_p, usecols=["id"])["id"].iloc[:n]
            emb = np.load(npy_p)[:n]
            for img_id, v in zip(ids, emb):
                print(img_id, np.round(v[:6], 4), "...", np.round(v[-2:], 4), file=f)

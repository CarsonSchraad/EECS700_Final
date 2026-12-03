# Tasks 2-6 + Q7: score matrix, genuine/impostor histograms, d', CMC, ROC/EER, per-condition d'
#
# Input:  outputs/GallerySet_binary.csv, outputs/ProbeSet_binary.csv (written by templates.py)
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

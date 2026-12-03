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


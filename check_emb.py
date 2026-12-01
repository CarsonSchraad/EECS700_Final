import numpy as np
from templates import make_projection

R = make_projection()
for n in ["gallery", "probe"]:
    X = np.load(f"outputs/{n}_emb.npy")
    norms = np.linalg.norm(X, axis=1)
    b32 = X @ R > 0
    b64 = X.astype(np.float64) @ R.astype(np.float64) > 0
    print(n, X.shape, "all finite:", np.isfinite(X).all(), "| norm min/max:", norms.min(), norms.max())
    print("  bits differing float32 vs float64:", (b32 != b64).sum(), "of", b64.size)
import cv2, numpy as np
from insightface.app import FaceAnalysis

app = FaceAnalysis(name="buffalo_l", providers=['CPUExecutionProvider'])
app.prepare(ctx_id=-1, det_size=(640,640))

paths = ["GallerySet/subject001/subject001_img1.jpg"] + \
        [f"ProbeSet/subject001/subject001_img{i}.jpg" for i in range(2, 6)]

for p in paths:
    img = cv2.imread(p)
    faces = app.get(img)
    print(p.split('/')[-1], "faces found:", len(faces), "| emb shape:", faces[0].normed_embedding.shape if faces else None)
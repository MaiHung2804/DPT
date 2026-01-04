import os
import cv2
import pickle
import argparse
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import hog

VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# =======================
# 1) TIỀN XỬ LÝ
# =======================
def preprocess_image(img_path, size=(128, 128)):
    img = cv2.imread(img_path)
    if img is None:
        return None
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return img


# =======================
# 2) ĐẶC TRƯNG MÀU (HSV)
# =======================
def extract_color_histogram(img, bins=(8, 8, 8)):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten().astype(np.float32)
    return hist


# =======================
# 3) ĐẶC TRƯNG HOG
# =======================
def extract_hog(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    feat = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )
    return feat.astype(np.float32)


# =======================
# 4) CHUẨN HÓA + COSINE
# =======================
def l2_normalize(v, eps=1e-10):
    norm = np.linalg.norm(v)
    if norm < eps:
        return v
    return v / norm


def cosine_sim(a, b, eps=1e-10):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < eps or nb < eps:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compute_score(query_color, query_hog, cand_color, cand_hog, alpha=0.5):
    sim_color = cosine_sim(query_color, cand_color)
    sim_hog = cosine_sim(query_hog, cand_hog)
    score = alpha * sim_color + (1 - alpha) * sim_hog
    return score, sim_color, sim_hog


# =======================
# 5) ĐỌC ẢNH TRONG DATASET
# =======================
def list_images_recursive(folder):
    paths = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(VALID_EXT):
                paths.append(os.path.join(root, f))
    paths.sort()
    return paths


# =======================
# 6) BUILD CHỈ MỤC
# =======================
def build_index(dataset_dir, index_path="indexes/index.pkl", size=(128, 128), bins=(8, 8, 8)):
    os.makedirs(os.path.dirname(index_path), exist_ok=True)

    image_paths = list_images_recursive(dataset_dir)
    if not image_paths:
        print(f"Không có ảnh trong '{dataset_dir}'.")
        return

    items = []
    for p in image_paths:
        img = preprocess_image(p, size=size)
        if img is None:
            print(f"Bỏ qua (đọc lỗi): {p}")
            continue

        color_feat = l2_normalize(extract_color_histogram(img, bins=bins))
        hog_feat = l2_normalize(extract_hog(img))

        items.append({
            "path": p,
            "color": color_feat,
            "hog": hog_feat
        })

    index_data = {
        "config": {
            "size": size,
            "bins": bins
        },
        "items": items
    }

    with open(index_path, "wb") as f:
        pickle.dump(index_data, f)

    print(f"Đã lưu chỉ mục vào: {index_path}")
    print(f"Tổng số ảnh đã đưa vào chỉ mục: {len(items)}")


def load_index(index_path="indexes/index.pkl"):
    with open(index_path, "rb") as f:
        return pickle.load(f)


# =======================
# 7) QUERY TOP-K
# =======================
def query_topk(query_image_path, index_path, topk=10, alpha=0.5, out_img=None):
    index_data = load_index(index_path)
    cfg = index_data["config"]
    items = index_data["items"]

    qimg = preprocess_image(query_image_path, size=tuple(cfg["size"]))
    if qimg is None:
        print("Không đọc được ảnh truy vấn.")
        return []

    q_color = l2_normalize(extract_color_histogram(qimg, bins=tuple(cfg["bins"])))
    q_hog = l2_normalize(extract_hog(qimg))

    results = []
    for it in items:
        score, sim_c, sim_h = compute_score(q_color, q_hog, it["color"], it["hog"], alpha=alpha)
        results.append((it["path"], score, sim_c, sim_h))

    results.sort(key=lambda x: x[1], reverse=True)
    results = results[:topk]

    print(f"\nTop-{topk} ảnh giống nhất (alpha={alpha}):")
    for i, (p, s, sc, sh) in enumerate(results, start=1):
        print(f"#{i}: {p} | score={s:.4f} | mau={sc:.4f} | hog={sh:.4f}")

    # lưu ảnh tổng hợp để chèn báo cáo
    if out_img:
        os.makedirs(os.path.dirname(out_img), exist_ok=True)
        save_query_montage(qimg, results, out_img)
        print(f"Đã lưu ảnh kết quả: {out_img}")

    return results


def save_query_montage(query_img_bgr, results, out_path, tile_size=(128, 128)):
    # 1 ảnh query + top kết quả
    cols = min(5, len(results) + 1)
    rows = 2 if (len(results) + 1) > cols else 1
    plt.figure(figsize=(12, 6))

    # Query
    plt.subplot(rows, cols, 1)
    plt.imshow(cv2.cvtColor(cv2.resize(query_img_bgr, tile_size), cv2.COLOR_BGR2RGB))
    plt.title("Anh truy van")
    plt.axis("off")

    # Results
    for i, (p, score, _, _) in enumerate(results, start=2):
        img = cv2.imread(p)
        if img is None:
            img = np.zeros((tile_size[1], tile_size[0], 3), dtype=np.uint8)
        else:
            img = cv2.resize(img, tile_size)

        plt.subplot(rows, cols, i)
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.title(f"{score:.2f}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# =======================
# 8) DỌN KHO (GOM NHÓM ẢNH GẦN TRÙNG)
# =======================
class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def clean_near_duplicates(index_path, alpha=0.5, threshold=0.93, out_txt="outputs/clusters.txt"):
    index_data = load_index(index_path)
    items = index_data["items"]
    n = len(items)
    if n == 0:
        print("Chỉ mục rỗng.")
        return

    uf = UnionFind(n)

    # so sánh cặp đôi (n^2) – đủ dùng cho 50–200 ảnh
    for i in range(n):
        for j in range(i + 1, n):
            score = alpha * cosine_sim(items[i]["color"], items[j]["color"]) + (1 - alpha) * cosine_sim(items[i]["hog"], items[j]["hog"])
            if score >= threshold:
                uf.union(i, j)

    # gom nhóm theo gốc
    groups = {}
    for i in range(n):
        root = uf.find(i)
        groups.setdefault(root, []).append(items[i]["path"])

    # chỉ lấy nhóm có >=2 ảnh (mới gọi là gần trùng)
    clusters = [g for g in groups.values() if len(g) >= 2]
    clusters.sort(key=lambda x: len(x), reverse=True)

    os.makedirs(os.path.dirname(out_txt), exist_ok=True)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(f"Ket qua gom nhom anh gan trung\n")
        f.write(f"alpha={alpha}, threshold={threshold}\n")
        f.write(f"So cum (>=2 anh): {len(clusters)}\n\n")
        for idx, cl in enumerate(clusters, start=1):
            f.write(f"Cum {idx} (so anh={len(cl)}):\n")
            for p in cl:
                f.write(f"  - {p}\n")
            f.write("\n")

    print(f"Đã xuất {len(clusters)} cụm ảnh gần trùng vào: {out_txt}")


# =======================
# 9) CHƯƠNG TRÌNH CHÍNH
# =======================
def main():
    parser = argparse.ArgumentParser(description="Truy van & don dep kho anh: mau HSV + HOG")
    parser.add_argument("--mode", choices=["build", "query", "clean"], required=True)

    parser.add_argument("--dataset", type=str, default="dataset", help="Thu muc kho anh")
    parser.add_argument("--index", type=str, default="indexes/index.pkl", help="File chi muc")

    parser.add_argument("--image", type=str, help="Anh truy van (dung cho mode=query)")
    parser.add_argument("--topk", type=int, default=10, help="So ket qua top-k (query)")
    parser.add_argument("--alpha", type=float, default=0.5, help="Trong so mau sac (0..1)")
    parser.add_argument("--threshold", type=float, default=0.93, help="Nguong gan trung (clean)")
    parser.add_argument("--out", type=str, default="", help="Duong dan luu anh ket qua (query) hoac file txt (clean)")

    args = parser.parse_args()

    if args.mode == "build":
        build_index(args.dataset, args.index)

    elif args.mode == "query":
        if not args.image:
            print("Thiếu --image cho chế độ query.")
            return
        out_img = args.out if args.out else ""
        query_topk(args.image, args.index, topk=args.topk, alpha=args.alpha, out_img=out_img if out_img else None)

    elif args.mode == "clean":
        out_txt = args.out if args.out else "outputs/clusters.txt"
        clean_near_duplicates(args.index, alpha=args.alpha, threshold=args.threshold, out_txt=out_txt)


if __name__ == "__main__":
    main()

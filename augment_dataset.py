import os
import cv2
import numpy as np
import random

# =============================
# CẤU HÌNH
# =============================
INPUT_DIR = "originals"
OUTPUT_DIR = "dataset"
N_VARIANTS_PER_IMAGE = 3   # mỗi ảnh gốc tạo thêm 2-3 ảnh na ná (đổi số này)
SEED = 42

random.seed(SEED)
np.random.seed(SEED)

VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def clamp_uint8(img):
    return np.clip(img, 0, 255).astype(np.uint8)


def adjust_brightness_contrast(img, alpha=1.0, beta=0):
    # alpha: độ tương phản (0.9..1.1), beta: độ sáng (-25..25)
    out = img.astype(np.float32) * alpha + beta
    return clamp_uint8(out)


def adjust_warm_cool(img, delta=0):
    # delta > 0: ấm hơn (tăng kênh đỏ, giảm kênh xanh lam)
    # delta < 0: lạnh hơn
    b, g, r = cv2.split(img.astype(np.int16))
    r = r + delta
    b = b - delta
    out = cv2.merge([b, g, r])
    return clamp_uint8(out)


def rotate_small(img, angle_deg=0.0):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    return cv2.warpAffine(
        img, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101
    )


def random_crop_and_resize(img, crop_ratio=0.92):
    # crop_ratio 0.90~0.97: crop nhẹ rồi resize về kích thước cũ
    h, w = img.shape[:2]
    new_w = int(w * crop_ratio)
    new_h = int(h * crop_ratio)
    if new_w < 2 or new_h < 2:
        return img

    x0 = random.randint(0, w - new_w)
    y0 = random.randint(0, h - new_h)
    crop = img[y0:y0 + new_h, x0:x0 + new_w]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)


def make_variant(img):
    out = img.copy()

    # 1) sáng/tối + tương phản nhẹ
    alpha = random.uniform(0.90, 1.10)
    beta = random.randint(-25, 25)
    out = adjust_brightness_contrast(out, alpha=alpha, beta=beta)

    # 2) ấm/lạnh
    delta = random.randint(-20, 20)
    out = adjust_warm_cool(out, delta=delta)

    # 3) crop nhẹ
    crop_ratio = random.uniform(0.90, 0.97)
    out = random_crop_and_resize(out, crop_ratio=crop_ratio)

    # 4) xoay nhẹ 2-5 độ
    angle = random.uniform(2, 5) * (1 if random.random() < 0.5 else -1)
    out = rotate_small(out, angle_deg=angle)

    return out


def list_images(folder):
    files = []
    for f in os.listdir(folder):
        if f.lower().endswith(VALID_EXT):
            files.append(f)
    files.sort()
    return files


def main():
    ensure_dir(OUTPUT_DIR)

    imgs = list_images(INPUT_DIR)
    if not imgs:
        print(f"Không thấy ảnh trong '{INPUT_DIR}'. Hãy bỏ ảnh gốc vào folder này.")
        return

    total_out = 0
    for fname in imgs:
        in_path = os.path.join(INPUT_DIR, fname)
        img = cv2.imread(in_path)
        if img is None:
            print(f"Bỏ qua (đọc lỗi): {fname}")
            continue

        name, ext = os.path.splitext(fname)

        # copy ảnh gốc sang dataset
        out_original = os.path.join(OUTPUT_DIR, f"{name}__orig{ext}")
        cv2.imwrite(out_original, img)
        total_out += 1

        # tạo biến thể
        for i in range(1, N_VARIANTS_PER_IMAGE + 1):
            var = make_variant(img)
            out_path = os.path.join(OUTPUT_DIR, f"{name}__v{i}{ext}")
            cv2.imwrite(out_path, var)
            total_out += 1

        print(f"OK: {fname} -> {1 + N_VARIANTS_PER_IMAGE} ảnh")

    print(f"\nXong! Tổng ảnh trong '{OUTPUT_DIR}': {total_out}")


if __name__ == "__main__":
    main()

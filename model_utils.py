import os
import json
import urllib.request

import cv2
import numpy as np
from PIL import Image
import tensorflow as tf

# =========================================================
# CẤU HÌNH ĐƯỜNG DẪN MODEL & NHÃN (EFFICIENTNETV2B0 - 12 LỚP)
# =========================================================
MODEL_CANDIDATES = [
    os.path.join("models", "fruit_model_inference.keras"),
    os.path.join("models", "fruit_efficientnetv2_best.keras"),
    "fruit_model_inference.keras",
    "fruit_efficientnetv2_best.keras",
]
LABEL_CANDIDATES = [
    os.path.join("models", "class_names.json"),
    "class_names.json",
]

# Nếu bạn lưu model trên GitHub Releases (repo Public), dán link tải vào 2 dòng dưới.
# Nếu đã đẩy thẳng file vào thư mục models/ bằng git push thì để trống "".
MODEL_URL = "https://github.com/Nam2110206/XLA-KNG/releases/download/v1.0/fruit_model_inference.keras"
LABELS_URL = "https://github.com/Nam2110206/XLA-KNG/releases/download/v1.0/class_names.json"

IMG_SIZE = (224, 224)

DEFAULT_CLASS_NAMES = [
    "FreshApple", "FreshBanana", "FreshGrape",
    "FreshMango", "FreshOrange", "FreshStrawberry",
    "RottenApple", "RottenBanana", "RottenGrape",
    "RottenMango", "RottenOrange", "RottenStrawberry",
]

FRUIT_DISPLAY_MAP = {
    "apple": "🍎 Táo",
    "banana": "🍌 Chuối",
    "grape": "🍇 Nho",
    "mango": "🥭 Xoài",
    "orange": "🍊 Cam / Quýt",
    "strawberry": "🍓 Dâu tây",
}

UI_TO_KEY_MAP = {v: k for k, v in FRUIT_DISPLAY_MAP.items()}

FRUIT_ADVICE_MAP = {
    "apple": {
        "fresh_preserve": "2 – 4 tuần (Ngăn mát 1°C – 4°C)",
        "warn_preserve": "1 – 2 ngày (Ưu tiên dùng sớm)",
        "rotten_preserve": "Dùng ngay phần lành / Loại bỏ phần hỏng",
        "fresh_advice": "Táo đạt độ tươi chuẩn, vỏ căng. Nên bọc giấy hoặc để ngăn rau quả riêng vì táo tiết khí ethylene làm chín nhanh các quả khác.",
        "warn_advice": "Vỏ bắt đầu có dấu hiệu thâm nhẹ hoặc chín kỹ. Nên kiểm tra độ cứng bằng tay và gọt vỏ dùng sớm.",
        "rotten_advice": "Phát hiện vùng thâm nhũn rõ rệt trên táo. Cần cắt bỏ hoàn toàn phần hư hoặc loại bỏ để tránh lây mốc sang quả khác.",
        "fresh_culinary": "Ăn tươi trực tiếp, làm salad táo, ép nước hoặc ăn kèm bơ đậu phộng.",
        "warn_culinary": "Gọt vỏ nấu sốt táo, sên mứt táo hoặc làm bánh táo nướng quế.",
        "rotten_culinary": "Không khuyến nghị chế biến nếu thịt quả đã nhũn, có mùi lên men.",
    },
    "banana": {
        "fresh_preserve": "3 – 5 ngày (Nhiệt độ phòng 18°C – 22°C)",
        "warn_preserve": "1 – 2 ngày (Chín kỹ)",
        "rotten_preserve": "Dùng ngay phần lành / Loại bỏ nếu đã lên men",
        "fresh_advice": "Chuối tươi đều màu. Bọc màng bọc thực phẩm quanh phần cuống nải để làm chậm quá trình thâm vỏ.",
        "warn_advice": "Chuối đã chín ngọt và có đốm nâu trên vỏ. Nên ăn trong 1–2 ngày hoặc bóc vỏ cấp đông.",
        "rotten_advice": "Vỏ thâm đen diện rộng hoặc dập nát. Kiểm tra kỹ mùi chua và độ nhũn của thịt quả trước khi dùng.",
        "fresh_culinary": "Ăn trực tiếp, trộn yến mạch sữa chua hoặc làm sinh tố.",
        "warn_culinary": "Rất hợp làm bánh chuối nướng (banana bread), kem chuối hoặc sinh tố chuối cacao.",
        "rotten_culinary": "Không nên sử dụng nếu thịt quả đã chảy nước hoặc có mùi rượu lên men.",
    },
    "grape": {
        "fresh_preserve": "5 – 7 ngày (Ngăn mát 0°C – 4°C)",
        "warn_preserve": "1 – 2 ngày (Lọc bỏ quả mềm)",
        "rotten_preserve": "Loại bỏ quả hỏng ngay để tránh lan cả chùm",
        "fresh_advice": "Nho còn căng mọng. Không rửa trước khi cất tủ lạnh; giữ nguyên chùm trong hộp thoáng khí có lót giấy thấm.",
        "warn_advice": "Một số quả có dấu hiệu nhăn hoặc nứt nhẹ. Hãy tách bỏ quả mềm và rửa ăn sớm phần còn chắc.",
        "rotten_advice": "Phát hiện dấu hiệu dập nhũn hoặc mốc trắng trên chùm nho. Nên loại bỏ phần hỏng để đảm bảo an toàn.",
        "fresh_culinary": "Rửa sạch ăn tươi, trộn salad trái cây hoặc cấp đông ăn như kẹo lạnh.",
        "warn_culinary": "Lọc những quả còn nguyên vẹn để ép nước hoặc nấu siro nho.",
        "rotten_culinary": "Không khuyến nghị chế biến thực phẩm nếu đã xuất hiện mốc hoặc mùi chua.",
    },
    "mango": {
        "fresh_preserve": "4 – 6 ngày (Nhiệt độ phòng đến khi chín, sau đó ngăn mát)",
        "warn_preserve": "1 – 2 ngày trong ngăn mát",
        "rotten_preserve": "Cắt bỏ vùng hỏng / Không tiếp tục bảo quản",
        "fresh_advice": "Xoài tươi đẹp. Để nơi thoáng mát cho chín tự nhiên rồi mới chuyển vào ngăn mát tủ lạnh.",
        "warn_advice": "Xoài đã chín kỹ, dễ thâm ở đầu cuống. Nên cắt ăn sớm hoặc cấp đông phần thịt quả.",
        "rotten_advice": "Vỏ có mảng thâm đen/nhũn lớn. Kiểm tra kỹ phần thịt bên trong, bỏ ngay nếu có dấu hiệu úng hoặc mùi lạ.",
        "fresh_culinary": "Ăn tươi, làm xôi xoài, xoài dầm hoặc gỏi xoài.",
        "warn_culinary": "Xay sinh tố xoài, làm kem xoài, panna cotta hoặc chè xoài.",
        "rotten_culinary": "Không khuyến nghị chế biến nếu thịt quả đã thâm đen và chảy nước.",
    },
    "orange": {
        "fresh_preserve": "1 – 2 tuần (Ngăn mát 4°C – 7°C)",
        "warn_preserve": "2 – 3 ngày (Ưu tiên vắt nước)",
        "rotten_preserve": "Cách ly và loại bỏ ngay để tránh lây bào tử mốc",
        "fresh_advice": "Cam/quýt còn tươi sáng. Để trong túi lưới hoặc khay thoáng khí ở ngăn mát, tránh bọc túi nilon kín gây đọng nước.",
        "warn_advice": "Vỏ bắt đầu héo hoặc có đốm sậm nhẹ. Nên ưu tiên vắt lấy nước dùng sớm.",
        "rotten_advice": "Cam hỏng rất dễ sinh mốc xanh/trắng và lây nhanh sang các quả xung quanh. Cần loại bỏ ngay.",
        "fresh_culinary": "Vắt nước cam tươi, ăn múi trực tiếp hoặc làm salad cam.",
        "warn_culinary": "Vắt nước uống ngay nếu ruột bên trong vẫn còn thơm, không bị đắng.",
        "rotten_culinary": "Không khuyến nghị sử dụng khi vỏ đã xuất hiện nấm mốc.",
    },
    "strawberry": {
        "fresh_preserve": "3 – 5 ngày (Ngăn mát 2°C – 4°C)",
        "warn_preserve": "Trong ngày (Cần dùng ngay)",
        "rotten_preserve": "Loại bỏ ngay quả nhũn/mốc",
        "fresh_advice": "Dâu tây đỏ mọng, tươi tốt. Không rửa trước khi cất; xếp 1 lớp trong hộp có lót khăn giấy khô hút ẩm.",
        "warn_advice": "Dâu tây rất nhạy cảm với độ ẩm, hãy lọc bỏ quả dập nhẹ và rửa ăn ngay trong ngày.",
        "rotten_advice": "Phát hiện dấu hiệu dập nhũn hoặc mốc trắng trên dâu tây. Nấm mốc dễ thấm sâu vào thịt quả mềm, nên bỏ.",
        "fresh_culinary": "Ăn tươi, trộn sữa chua Hy Lạp, trang trí bánh hoặc làm sinh tố.",
        "warn_culinary": "Cắt bỏ phần dập nhẹ, sên mứt dâu tây hoặc nấu siro dâu.",
        "rotten_culinary": "Không khuyến nghị chế biến thực phẩm khi dâu đã nhũn hoặc mốc.",
    },
}


# =========================================================
# PHẦN 1: MÔ HÌNH DEEP LEARNING (EFFICIENTNETV2B0 - TENSORFLOW/KERAS)
# =========================================================
def _download_if_missing(url: str, save_path: str):
    if url and not os.path.exists(save_path):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        urllib.request.urlretrieve(url, save_path)


def _normalize_fruit_key(raw_name: str):
    """Chuẩn hóa mọi biến thể tên quả (FreshApple, apples, 🍎 Táo...) về 1 trong 6 khóa chuẩn."""
    if not raw_name:
        return None
    low = raw_name.lower()
    if "apple" in low or "táo" in low:
        return "apple"
    if "banana" in low or "chuối" in low:
        return "banana"
    if "grape" in low or "nho" in low:
        return "grape"
    if "mango" in low or "xoài" in low:
        return "mango"
    if "orange" in low or "cam" in low or "quýt" in low:
        return "orange"
    if "strawberry" in low or "dâu" in low:
        return "strawberry"
    return None


def _parse_class_label(label: str):
    low = label.lower()
    if low.startswith("fresh"):
        return "Fresh", _normalize_fruit_key(label[5:]) or label[5:]
    if low.startswith("rotten"):
        return "Rotten", _normalize_fruit_key(label[6:]) or label[6:]
    return "Other", label


def load_freshness_model(device=None):
    """
    Nạp mô hình EfficientNetV2B0 (.keras) và danh sách nhãn (class_names.json).
    Trả về tuple 3 phần tử (model, class_names, device_name) để tương thích hoàn toàn với app.py.
    """
    model_path = next((p for p in MODEL_CANDIDATES if os.path.exists(p)), None)

    if model_path is None and MODEL_URL:
        target_path = MODEL_CANDIDATES[0]
        _download_if_missing(MODEL_URL, target_path)
        model_path = target_path

    if model_path is None or not os.path.exists(model_path):
        raise FileNotFoundError(
            "Không tìm thấy file model `.keras` trong thư mục `models/` "
            "(`fruit_model_inference.keras` hoặc `fruit_efficientnetv2_best.keras`). "
            "Hãy đẩy file model vào `models/` hoặc điền link GitHub Releases vào `MODEL_URL` trong `model_utils.py`."
        )

    labels_path = next((p for p in LABEL_CANDIDATES if os.path.exists(p)), None)
    if labels_path is None and LABELS_URL:
        target_labels = LABEL_CANDIDATES[0]
        _download_if_missing(LABELS_URL, target_labels)
        labels_path = target_labels

    if labels_path and os.path.exists(labels_path):
        with open(labels_path, "r", encoding="utf-8") as f:
            class_names = json.load(f)
    else:
        class_names = list(DEFAULT_CLASS_NAMES)

    model = tf.keras.models.load_model(model_path, compile=False)
    gpus = tf.config.list_physical_devices("GPU")
    device_name = "GPU" if gpus else "CPU"
    return model, class_names, device_name


def _predict_probs_tta(model, rgb_image: Image.Image) -> np.ndarray:
    """
    Suy luận bằng EfficientNetV2B0 với TTA 4 góc lật.
    Lưu ý: Giữ nguyên pixel trong dải [0, 255] vì model đã bật include_preprocessing=True.
    """
    img_224 = rgb_image.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.array(img_224, dtype=np.float32)

    batch = np.stack([
        arr,
        np.fliplr(arr),
        np.flipud(arr),
        np.fliplr(np.flipud(arr)),
    ], axis=0)

    preds = model.predict(batch, verbose=0)
    return np.mean(preds, axis=0)


# =========================================================
# PHẦN 2: PIPELINE XỬ LÝ ẢNH OPENCV (GIỮ NGUYÊN + MỞ RỘNG 6 LOẠI QUẢ)
# =========================================================
def doc_anh(duong_dan):
    if not os.path.exists(duong_dan):
        print("Khong tim thay file anh:", duong_dan)
        return None
    anh = cv2.imread(duong_dan)
    if anh is None:
        print("Khong doc duoc anh:", duong_dan)
        return None
    return anh


def tien_xu_ly_anh(anh, kich_thuoc=360):
    h, w = anh.shape[:2]
    ty_le = kich_thuoc / max(h, w)
    w_moi = max(1, int(w * ty_le))
    h_moi = max(1, int(h * ty_le))
    anh_resize = cv2.resize(anh, (w_moi, h_moi), interpolation=cv2.INTER_AREA)
    # Bilateral Filter giúp làm mịn nhiễu bề mặt vỏ nhưng vẫn giữ sắc nét biên vết thâm
    anh_loc = cv2.bilateralFilter(anh_resize, d=7, sigmaColor=50, sigmaSpace=50)
    return anh_loc


def _uoc_luong_khung_grabcut(anh_hsv, multi_fruit=False):
    h, w = anh_hsv.shape[:2]
    if multi_fruit:
        rect_mac_dinh = (int(w * 0.05), int(h * 0.05), int(w * 0.90), int(h * 0.90))
    else:
        rect_mac_dinh = (int(w * 0.08), int(h * 0.08), int(w * 0.84), int(h * 0.84))

    kenh_s = anh_hsv[:, :, 1]
    _, thresh_s = cv2.threshold(kenh_s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh_s = cv2.morphologyEx(thresh_s, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    thresh_s = cv2.morphologyEx(thresh_s, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    contours, _ = cv2.findContours(thresh_s, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return rect_mac_dinh

    if not multi_fruit:
        cnt_max = max(contours, key=cv2.contourArea)
        area_ratio = cv2.contourArea(cnt_max) / float(h * w)
        if area_ratio < 0.05 or area_ratio > 0.92:
            return rect_mac_dinh

        x, y, bw, bh = cv2.boundingRect(cnt_max)
        pad_x, pad_y = int(w * 0.05), int(h * 0.05)
        x1 = max(1, x - pad_x)
        y1 = max(1, y - pad_y)
        x2 = min(w - 2, x + bw + pad_x)
        y2 = min(h - 2, y + bh + pad_y)
    else:
        xs1, ys1, xs2, ys2 = [], [], [], []
        for cnt in contours:
            area_ratio = cv2.contourArea(cnt) / float(h * w)
            if 0.02 <= area_ratio <= 0.95:
                x, y, bw, bh = cv2.boundingRect(cnt)
                xs1.append(x)
                ys1.append(y)
                xs2.append(x + bw)
                ys2.append(y + bh)

        if not xs1:
            return rect_mac_dinh

        pad_x, pad_y = int(w * 0.04), int(h * 0.04)
        x1 = max(1, min(xs1) - pad_x)
        y1 = max(1, min(ys1) - pad_y)
        x2 = min(w - 2, max(xs2) + pad_x)
        y2 = min(h - 2, max(ys2) + pad_y)

    if (x2 - x1) < w * 0.18 or (y2 - y1) < h * 0.18:
        return rect_mac_dinh

    return (x1, y1, x2 - x1, y2 - y1)


def _loc_cum_qua_hop_le(cnt, anh_hsv, is_clean_bg):
    """Lọc bớt vật thể nền giả (độ bão hòa quá thấp hoặc hình dạng quá rỗng/méo)."""
    area = cv2.contourArea(cnt)
    if area <= 0:
        return False

    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)
    solidity = area / float(hull_area) if hull_area > 0 else 0.0
    if solidity < 0.52:
        return False

    if not is_clean_bg:
        mask_tmp = np.zeros(anh_hsv.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask_tmp, [cnt], -1, 255, thickness=cv2.FILLED)
        sat_vals = anh_hsv[:, :, 1][mask_tmp > 0]
        if len(sat_vals) == 0 or float(np.mean(sat_vals)) < 32.0:
            return False

    return True


def phan_doan_nhieu_qua(anh, multi_fruit="auto", min_area_ratio=0.025):
    """
    Tách đối tượng quả khỏi nền.
    - multi_fruit=False : Chỉ giữ 1 quả lớn nhất (nhanh, miễn nhiễm vật thể nền rìa ảnh).
    - multi_fruit=True  : Giữ tất cả các quả đặt rời nhau (>= min_area_ratio khung hình).
    - multi_fruit="auto": Tự nhận diện 1 hay nhiều quả, kèm lọc chống nhận nhầm nền tạp.
    """
    h, w = anh.shape[:2]
    anh_hsv = cv2.cvtColor(anh, cv2.COLOR_BGR2HSV)

    nen_trang = (anh_hsv[:, :, 1] < 25) & (anh_hsv[:, :, 2] > 235)
    nen_den = anh_hsv[:, :, 2] < 12
    is_clean_bg = float(np.mean(nen_trang)) > 0.15

    use_union_rect = multi_fruit is True or multi_fruit == "auto"

    if is_clean_bg:
        mask_raw = np.where(nen_trang | nen_den, 0, 255).astype(np.uint8)
    else:
        mask = np.zeros((h, w), np.uint8)
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        rect = _uoc_luong_khung_grabcut(anh_hsv, multi_fruit=use_union_rect)

        try:
            cv2.grabCut(anh, mask, rect, bgdModel, fgdModel, 3, cv2.GC_INIT_WITH_RECT)
            mask_raw = np.where(
                (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0
            ).astype(np.uint8)
        except Exception:
            mask_raw = np.ones((h, w), dtype=np.uint8) * 255

        mask_raw[nen_trang | nen_den] = 0

    if multi_fruit is False:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask_raw = cv2.morphologyEx(mask_raw, cv2.MORPH_CLOSE, kernel)
        mask_raw = cv2.morphologyEx(mask_raw, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cnt_max = max(contours, key=cv2.contourArea)
            if cv2.contourArea(cnt_max) > (h * w * 0.05):
                mask_one = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(mask_one, [cnt_max], -1, 255, thickness=cv2.FILLED)
                return [mask_one]
        return [np.ones((h, w), dtype=np.uint8) * 255]

    mask_raw = cv2.morphologyEx(
        mask_raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    mask_raw = cv2.morphologyEx(
        mask_raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )

    contours, _ = cv2.findContours(mask_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return [np.ones((h, w), dtype=np.uint8) * 255]

    min_area = h * w * min_area_ratio
    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= min_area:
            candidates.append((area, cnt))

    if not candidates:
        return [np.ones((h, w), dtype=np.uint8) * 255]

    candidates.sort(key=lambda item: item[0], reverse=True)
    max_area = candidates[0][0]

    valid_items = []
    for area, cnt in candidates:
        if multi_fruit == "auto":
            rel_min = 0.12 if is_clean_bg else 0.22
            if area < max_area * rel_min:
                continue
            if len(valid_items) > 0 and not _loc_cum_qua_hop_le(cnt, anh_hsv, is_clean_bg):
                continue
        else:
            if not is_clean_bg and not _loc_cum_qua_hop_le(cnt, anh_hsv, is_clean_bg):
                continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        valid_items.append((y, x, cnt))

    if not valid_items:
        cnt_top = candidates[0][1]
        mask_one = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask_one, [cnt_top], -1, 255, thickness=cv2.FILLED)
        return [mask_one]

    row_step = max(40, h // 4)
    valid_items.sort(key=lambda item: (item[0] // row_step, item[1]))

    danh_sach_mask = []
    for _, _, cnt in valid_items:
        mask_i = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask_i, [cnt], -1, 255, thickness=cv2.FILLED)
        danh_sach_mask.append(mask_i)

    return danh_sach_mask


def phan_doan_qua(anh, multi_fruit="auto"):
    """Giữ tương thích ngược: trả về mask hợp nhất của các quả tìm được."""
    danh_sach_mask = phan_doan_nhieu_qua(anh, multi_fruit=multi_fruit)
    mask_tong = np.zeros(anh.shape[:2], dtype=np.uint8)
    for m in danh_sach_mask:
        mask_tong = cv2.bitwise_or(mask_tong, m)
    return mask_tong


def _chuan_hoa_loai_qua(loai_qua, anh_hsv, anh_lab, mask_qua):
    key = _normalize_fruit_key(loai_qua)
    if key:
        return key

    # Dự phòng: tự ước lượng nhóm quả thuần bằng hình thái + màu sắc OpenCV
    contours, _ = cv2.findContours(mask_qua, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    aspect_ratio = 1.0
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        if min(rw, rh) > 1:
            aspect_ratio = max(rw, rh) / min(rw, rh)

    h_vals = anh_hsv[:, :, 0][mask_qua > 0]
    a_vals = anh_lab[:, :, 1][mask_qua > 0]
    b_vals = anh_lab[:, :, 2][mask_qua > 0]
    if len(h_vals) == 0:
        return "apple"

    h_med = float(np.median(h_vals))
    a_ref = float(np.percentile(a_vals, 75))
    b_ref = float(np.percentile(b_vals, 75))

    if aspect_ratio >= 1.65 or (18 <= h_med <= 35 and b_ref > 155 and a_ref < 145):
        return "banana"
    if 8 <= h_med <= 21 and a_ref > 142 and b_ref > 155:
        return "orange"
    return "apple"


def _tao_mask_phan_tich_loi(mask_qua, loai_qua_norm):
    kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_loi = cv2.erode(mask_qua, kernel_erode, iterations=1)
    if np.count_nonzero(mask_loi) < 50:
        mask_loi = mask_qua.copy()

    # Chuối: loại trừ 10% hai đầu trục dài nhất (cuống và núm vốn sẫm màu tự nhiên)
    if loai_qua_norm == "banana":
        contours, _ = cv2.findContours(mask_loi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            rect = cv2.minAreaRect(cnt)
            box = cv2.boxPoints(rect)
            e1 = box[1] - box[0]
            e2 = box[2] - box[1]
            vec = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
            norm = np.linalg.norm(vec)
            if norm > 1e-5:
                u = vec / norm
                ys, xs = np.where(mask_loi > 0)
                if len(xs) > 0:
                    proj = xs * u[0] + ys * u[1]
                    p_min, p_max = float(proj.min()), float(proj.max())
                    margin = 0.10 * (p_max - p_min)
                    loai_bo = (proj < p_min + margin) | (proj > p_max - margin)
                    mask_loi[ys[loai_bo], xs[loai_bo]] = 0

    return mask_loi


def _tinh_moc_vo_khoe_va_khong_gian_sang(anh_hsv, anh_lab, mask_loi):
    choi_sang = (anh_hsv[:, :, 2] > 238) & (anh_hsv[:, :, 1] < 38)
    valid_mask = (mask_loi > 0) & (~choi_sang)
    if np.count_nonzero(valid_mask) < 30:
        valid_mask = mask_loi > 0

    if np.count_nonzero(valid_mask) == 0:
        return None

    v_ref = float(np.percentile(anh_hsv[:, :, 2][valid_mask], 75))
    l_ref = float(np.percentile(anh_lab[:, :, 0][valid_mask], 75))
    a_ref = float(np.percentile(anh_lab[:, :, 1][valid_mask], 75))
    b_ref = float(np.percentile(anh_lab[:, :, 2][valid_mask], 75))

    _, _, bw, bh = cv2.boundingRect(mask_loi)
    k_ref = max(1, min(bw, bh))
    k_blur = max(15, min(51, int(k_ref * 0.35) | 1))
    k_bh = max(9, min(25, int(k_ref * 0.18) | 1))

    L_raw = anh_lab[:, :, 0].astype(np.float32)
    l_med = float(np.median(L_raw[valid_mask]))
    L_filled = np.where(mask_loi > 0, L_raw, l_med).astype(np.float32)

    bg_illum = cv2.GaussianBlur(L_filled, (k_blur, k_blur), 0)
    L_norm = np.clip((L_filled / (bg_illum + 1e-5)) * 128.0, 0, 255).astype(np.float32)

    kernel_bh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bh, k_bh))
    blackhat = cv2.morphologyEx(L_filled.astype(np.uint8), cv2.MORPH_BLACKHAT, kernel_bh)

    return {
        "v_ref": v_ref,
        "l_ref": l_ref,
        "a_ref": a_ref,
        "b_ref": b_ref,
        "L_norm": L_norm,
        "blackhat": blackhat,
        "choi_sang": choi_sang,
    }


def tao_mask_mau(anh, mask_qua, loai_qua=None):
    anh_hsv = cv2.cvtColor(anh, cv2.COLOR_BGR2HSV)
    anh_lab = cv2.cvtColor(anh, cv2.COLOR_BGR2LAB)

    loai_qua_norm = _chuan_hoa_loai_qua(loai_qua, anh_hsv, anh_lab, mask_qua)
    mask_loi = _tao_mask_phan_tich_loi(mask_qua, loai_qua_norm)
    stats = _tinh_moc_vo_khoe_va_khong_gian_sang(anh_hsv, anh_lab, mask_loi)
    if stats is None:
        return np.zeros_like(mask_qua)

    H = anh_hsv[:, :, 0].astype(np.float32)
    S = anh_hsv[:, :, 1].astype(np.float32)
    V = anh_hsv[:, :, 2].astype(np.float32)
    L = anh_lab[:, :, 0].astype(np.float32)
    A = anh_lab[:, :, 1].astype(np.float32)
    B = anh_lab[:, :, 2].astype(np.float32)

    v_ref, l_ref, a_ref, b_ref = stats["v_ref"], stats["l_ref"], stats["a_ref"], stats["b_ref"]
    L_norm = stats["L_norm"]
    blackhat = stats["blackhat"]
    delta_ab = np.sqrt((A - a_ref) ** 2 + (B - b_ref) ** 2)

    if loai_qua_norm == "banana":
        mask_mau = (
            (mask_loi > 0) &
            ((L_norm < 108) | (blackhat > 22)) &
            (V < v_ref * 0.78) &
            (H >= 4) & (H <= 26) &
            (S >= 35)
        )
        close_size = 5
    elif loai_qua_norm == "orange" or (loai_qua_norm == "mango" and a_ref > 145):
        mask_mau = (
            (mask_loi > 0) &
            ((L_norm < 114) | (blackhat > 18)) &
            (V < v_ref * 0.86) &
            (L < l_ref * 0.92) &
            (H >= 8) & (H <= 32) &
            ((A < a_ref - 6) | (delta_ab > 20))
        )
        close_size = 9
    elif loai_qua_norm == "grape":
        # Nho (nhất là nho tím/đen): ưu tiên chênh lệch độ sáng cục bộ để tránh báo giả
        mask_mau = (
            (mask_loi > 0) &
            ((L_norm < 102) | (blackhat > 24)) &
            (V < v_ref * 0.76) &
            (H >= 6) & (H <= 28) &
            (S >= 35)
        )
        close_size = 5
    elif loai_qua_norm == "strawberry":
        # Dâu tây: loại trừ đài lá xanh (H 35..85), chỉ bắt vùng nâu sậm / thâm nhũn
        mask_mau = (
            (mask_loi > 0) &
            ((L_norm < 106) | (blackhat > 22)) &
            (V < v_ref * 0.75) &
            (L < l_ref * 0.82) &
            ((H <= 24) | (H >= 165)) &
            (S >= 30)
        )
        close_size = 7
    else:
        # Táo & Xoài vàng/xanh
        mask_mau = (
            (mask_loi > 0) &
            ((L_norm < 112) | (blackhat > 18)) &
            (V < v_ref * 0.80) &
            (L < l_ref * 0.86) &
            (H >= 5) & (H <= 28) &
            (S >= 35)
        )
        close_size = 9

    mask_mau = mask_mau.astype(np.uint8) * 255
    mask_mau = cv2.morphologyEx(
        mask_mau, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    )
    mask_mau = cv2.morphologyEx(
        mask_mau, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    return mask_mau


def tao_mask_moc(anh, mask_qua, loai_qua=None):
    """Phát hiện nấm mốc trắng phấn / mốc xanh lục (đặc trưng của Cam, Dâu tây, Nho)."""
    anh_hsv = cv2.cvtColor(anh, cv2.COLOR_BGR2HSV)
    anh_lab = cv2.cvtColor(anh, cv2.COLOR_BGR2LAB)

    loai_qua_norm = _chuan_hoa_loai_qua(loai_qua, anh_hsv, anh_lab, mask_qua)
    if loai_qua_norm not in ("orange", "strawberry", "grape"):
        return np.zeros_like(mask_qua)

    mask_loi = _tao_mask_phan_tich_loi(mask_qua, loai_qua_norm)
    stats = _tinh_moc_vo_khoe_va_khong_gian_sang(anh_hsv, anh_lab, mask_loi)
    if stats is None:
        return np.zeros_like(mask_qua)

    H = anh_hsv[:, :, 0].astype(np.float32)
    S = anh_hsv[:, :, 1].astype(np.float32)
    V = anh_hsv[:, :, 2].astype(np.float32)
    L = anh_lab[:, :, 0].astype(np.float32)
    choi_sang = stats["choi_sang"]

    if loai_qua_norm == "orange":
        moc_trang = (mask_loi > 0) & (~choi_sang) & (S < 68) & (L >= 115) & (V < 238)
        moc_xanh = (mask_loi > 0) & (H >= 35) & (H <= 88) & (S >= 28) & (V >= 55)
        mask_moc = (moc_trang | moc_xanh).astype(np.uint8) * 255
    else:
        # Dâu tây & Nho: chủ yếu mốc trắng xám bông mịn (tránh bắt nhầm lá xanh của dâu/cuống nho)
        moc_trang = (mask_loi > 0) & (~choi_sang) & (S < 45) & (L >= 140) & (V < 235)
        mask_moc = moc_trang.astype(np.uint8) * 255

    mask_moc = cv2.morphologyEx(
        mask_moc, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )
    mask_moc = cv2.morphologyEx(
        mask_moc, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    return mask_moc


def tao_mask_vung_toi(anh, mask_qua, loai_qua=None):
    anh_hsv = cv2.cvtColor(anh, cv2.COLOR_BGR2HSV)
    anh_lab = cv2.cvtColor(anh, cv2.COLOR_BGR2LAB)

    loai_qua_norm = _chuan_hoa_loai_qua(loai_qua, anh_hsv, anh_lab, mask_qua)
    mask_loi = _tao_mask_phan_tich_loi(mask_qua, loai_qua_norm)
    stats = _tinh_moc_vo_khoe_va_khong_gian_sang(anh_hsv, anh_lab, mask_loi)
    if stats is None:
        return np.zeros_like(mask_qua)

    kenh_v = anh_hsv[:, :, 2].astype(np.float32)
    kenh_l = anh_lab[:, :, 0].astype(np.float32)
    v_ref, l_ref = stats["v_ref"], stats["l_ref"]
    L_norm = stats["L_norm"]
    blackhat = stats["blackhat"]

    if loai_qua_norm == "grape":
        # Nho tím/đen có độ sáng tự nhiên thấp -> chỉ bắt đốm sụt sáng cục bộ mạnh
        toi_cuc_bo = (
            ((L_norm < 96) | (blackhat > 28)) &
            (kenh_v < v_ref * 0.72) &
            (kenh_l < l_ref * 0.78)
        )
        mask_vung_toi = ((mask_loi > 0) & toi_cuc_bo).astype(np.uint8) * 255
    else:
        toi_cuc_bo = (
            ((L_norm < 104) | (blackhat > 24)) &
            (kenh_v < v_ref * 0.80) &
            (kenh_l < l_ref * 0.85)
        )
        hoai_tu_den = (kenh_v < 72) & (L_norm < 115)
        mask_vung_toi = ((mask_loi > 0) & (toi_cuc_bo | hoai_tu_den)).astype(np.uint8) * 255

    close_size = 5 if loai_qua_norm in ("banana", "grape") else 9
    mask_vung_toi = cv2.morphologyEx(
        mask_vung_toi, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    )
    mask_vung_toi = cv2.morphologyEx(
        mask_vung_toi, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    return mask_vung_toi


def phan_tich_contour_vung_hong(defect_mask, mask_qua, min_area_pct=0.15):
    """Tách từng cụm vết hỏng bằng Contour, lọc nhiễu hạt và đo vết lớn nhất."""
    tong_pixel_qua = max(1, np.count_nonzero(mask_qua))
    contours, _ = cv2.findContours(defect_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid_contours = []
    areas_pct = []
    clean_mask = np.zeros_like(defect_mask)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        area_pct = (area / tong_pixel_qua) * 100.0
        if area_pct >= min_area_pct:
            valid_contours.append((area_pct, cnt))
            areas_pct.append(area_pct)
            cv2.drawContours(clean_mask, [cnt], -1, 255, thickness=cv2.FILLED)

    valid_contours.sort(key=lambda x: x[0], reverse=True)
    sorted_contours = [item[1] for item in valid_contours]

    return {
        "clean_mask": clean_mask,
        "contours": sorted_contours,
        "num_defects": len(sorted_contours),
        "total_defect_ratio": round(float(sum(areas_pct)), 1),
        "max_defect_ratio": round(float(max(areas_pct)), 1) if areas_pct else 0.0,
    }


def tinh_ty_le_mask(mask, mask_qua):
    so_pixel_qua = np.count_nonzero(mask_qua)
    if so_pixel_qua == 0:
        return 0.0
    return round(float(np.count_nonzero(mask) / so_pixel_qua * 100), 1)


def xu_ly_anh_opencv(duong_dan, loai_qua=None, multi_fruit="auto"):
    anh_goc = doc_anh(duong_dan)
    if anh_goc is None:
        return None

    kich_thuoc = 360 if multi_fruit is False else 440
    anh_xu_ly = tien_xu_ly_anh(anh_goc, kich_thuoc=kich_thuoc)
    mask_qua = phan_doan_qua(anh_xu_ly, multi_fruit=multi_fruit)
    mask_mau = tao_mask_mau(anh_xu_ly, mask_qua, loai_qua=loai_qua)
    mask_vung_toi = tao_mask_vung_toi(anh_xu_ly, mask_qua, loai_qua=loai_qua)
    mask_moc = tao_mask_moc(anh_xu_ly, mask_qua, loai_qua=loai_qua)

    defect_raw = cv2.bitwise_or(cv2.bitwise_or(mask_mau, mask_vung_toi), mask_moc)
    contour_info = phan_tich_contour_vung_hong(defect_raw, mask_qua)

    ty_le_mau = tinh_ty_le_mask(mask_mau, mask_qua)
    ty_le_vung_toi = tinh_ty_le_mask(mask_vung_toi, mask_qua)
    ty_le_moc = tinh_ty_le_mask(mask_moc, mask_qua)

    return {
        "anh_goc": anh_goc,
        "anh_xu_ly": anh_xu_ly,
        "mask_qua": mask_qua,
        "mask_mau": mask_mau,
        "mask_vung_toi": mask_vung_toi,
        "mask_moc": mask_moc,
        "mask_vung_hong": contour_info["clean_mask"],
        "contours_hong": contour_info["contours"],
        "so_vet_hong": contour_info["num_defects"],
        "ty_le_vet_lon_nhat": contour_info["max_defect_ratio"],
        "ty_le_mau": ty_le_mau,
        "ty_le_vung_toi": ty_le_vung_toi,
        "ty_le_moc": ty_le_moc,
    }


def analyze_opencv_features(
    rgb_image: Image.Image,
    max_size: int = None,
    fruit_hint: str = None,
    multi_fruit="auto"
):
    """Phân tích định lượng bề mặt bằng OpenCV (tích hợp đơn quả & đa quả)."""
    if max_size is None:
        max_size = 360 if multi_fruit is False else 440

    img_rgb = np.array(rgb_image)
    img_bgr_raw = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    anh_xu_ly = tien_xu_ly_anh(img_bgr_raw, kich_thuoc=max_size)
    h, w = anh_xu_ly.shape[:2]
    danh_sach_mask = phan_doan_nhieu_qua(anh_xu_ly, multi_fruit=multi_fruit)

    mask_tong = np.zeros((h, w), dtype=np.uint8)
    defect_tong = np.zeros((h, w), dtype=np.uint8)
    per_fruit = []
    all_defect_contours = []

    for idx, mask_i in enumerate(danh_sach_mask, start=1):
        mask_tong = cv2.bitwise_or(mask_tong, mask_i)
        x, y, bw, bh = cv2.boundingRect(mask_i)

        pad = 12
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(w, x + bw + pad), min(h, y + bh + pad)
        anh_roi = anh_xu_ly[y1:y2, x1:x2]
        mask_roi = mask_i[y1:y2, x1:x2]

        mask_mau = tao_mask_mau(anh_roi, mask_roi, loai_qua=fruit_hint)
        mask_vung_toi = tao_mask_vung_toi(anh_roi, mask_roi, loai_qua=fruit_hint)
        mask_moc = tao_mask_moc(anh_roi, mask_roi, loai_qua=fruit_hint)

        defect_raw = cv2.bitwise_or(cv2.bitwise_or(mask_mau, mask_vung_toi), mask_moc)
        contour_info = phan_tich_contour_vung_hong(defect_raw, mask_roi)
        defect_clean = contour_info["clean_mask"]

        defect_tong[y1:y2, x1:x2] = cv2.bitwise_or(defect_tong[y1:y2, x1:x2], defect_clean)
        offset = np.array([[[x1, y1]]], dtype=np.int32)
        shifted_contours = [cnt + offset for cnt in contour_info["contours"]]
        all_defect_contours.extend(shifted_contours)

        brown_r = tinh_ty_le_mask(cv2.bitwise_and(mask_mau, defect_clean), mask_roi)
        dark_r = tinh_ty_le_mask(cv2.bitwise_and(mask_vung_toi, defect_clean), mask_roi)
        mold_r = tinh_ty_le_mask(cv2.bitwise_and(mask_moc, defect_clean), mask_roi)
        total_r = contour_info["total_defect_ratio"]
        max_r = contour_info["max_defect_ratio"]
        n_def = contour_info["num_defects"]

        penalty = (total_r * 1.4) + (max_r * 2.2) + (mold_r * 2.5)
        score_i = int(np.clip(round(100 - penalty), 5, 100))

        if score_i >= 75:
            status_cv = "Tươi"
        elif score_i >= 50:
            status_cv = "Cần kiểm tra"
        else:
            status_cv = "Kém tươi"

        per_fruit.append({
            "fruit_id": idx,
            "bbox": (x, y, bw, bh),
            "surface_score": score_i,
            "status_cv": status_cv,
            "brown_ratio": brown_r,
            "dark_ratio": dark_r,
            "mold_ratio": mold_r,
            "total_defect_ratio": total_r,
            "max_defect_ratio": max_r,
            "num_defects": n_def,
        })

    worst = min(per_fruit, key=lambda item: item["surface_score"])
    total_defects_all = sum(item["num_defects"] for item in per_fruit)

    img_hsv = cv2.cvtColor(anh_xu_ly, cv2.COLOR_BGR2HSV)
    hue_vals = img_hsv[:, :, 0][mask_tong > 0]
    sat_vals = img_hsv[:, :, 1][mask_tong > 0]
    mean_sat = float(np.mean(sat_vals)) if len(sat_vals) > 0 else 128.0
    std_hue = float(np.std(hue_vals)) if len(hue_vals) > 0 else 15.0

    # Trực quan hóa vùng tổn thương & đường bao quả
    img_vis_rgb = cv2.cvtColor(anh_xu_ly, cv2.COLOR_BGR2RGB)
    segmented_vis = cv2.bitwise_and(img_vis_rgb, img_vis_rgb, mask=mask_tong)
    faded_bg = (img_vis_rgb * 0.25).astype(np.uint8)
    bg_part = cv2.bitwise_and(faded_bg, faded_bg, mask=cv2.bitwise_not(mask_tong))
    base_vis = cv2.add(segmented_vis, bg_part)

    overlay = base_vis.copy()
    overlay[defect_tong > 0] = [235, 35, 35]
    visual_analysis = cv2.addWeighted(base_vis, 0.58, overlay, 0.42, 0)

    cv2.drawContours(visual_analysis, all_defect_contours, -1, (255, 215, 0), 1)

    if len(per_fruit) == 1:
        cnts_one, _ = cv2.findContours(danh_sach_mask[0], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(visual_analysis, cnts_one, -1, (46, 204, 113), 2)

        for idx, cnt in enumerate(all_defect_contours[:5], start=1):
            M = cv2.moments(cnt)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.putText(
                    visual_analysis,
                    f"#{idx}",
                    (max(4, cx - 8), max(14, cy + 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
    else:
        for mask_i, info in zip(danh_sach_mask, per_fruit):
            score_i = info["surface_score"]
            if score_i >= 75:
                border_color = (46, 204, 113)
            elif score_i >= 50:
                border_color = (243, 156, 18)
            else:
                border_color = (231, 76, 60)

            cnts_i, _ = cv2.findContours(mask_i, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(visual_analysis, cnts_i, -1, border_color, 2)

            x, y, bw, bh = info["bbox"]
            label = f"Q{info['fruit_id']}: {score_i}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            lx = max(2, min(w - tw - 6, x + 2))
            ly = max(th + 6, y + th + 4)

            cv2.rectangle(visual_analysis, (lx - 2, ly - th - 4), (lx + tw + 3, ly + 3), (20, 20, 20), -1)
            cv2.putText(
                visual_analysis,
                label,
                (lx, ly),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                border_color,
                1,
                cv2.LINE_AA,
            )

    return {
        "brown_ratio": worst["brown_ratio"],
        "dark_ratio": worst["dark_ratio"],
        "mold_ratio": worst["mold_ratio"],
        "total_defect_ratio": worst["total_defect_ratio"],
        "max_defect_ratio": worst["max_defect_ratio"],
        "num_defects": total_defects_all,
        "surface_score": worst["surface_score"],
        "mean_sat": round(mean_sat, 1),
        "std_hue": round(std_hue, 1),
        "fruit_count": len(per_fruit),
        "per_fruit": per_fruit,
        "visual_analysis": Image.fromarray(visual_analysis),
    }


# =========================================================
# PHẦN 3: PHÂN TÍCH TỔNG HỢP HYBRID AI (EFFICIENTNETV2B0 + OPENCV)
# =========================================================
def analyze_fruit_image(
    image: Image.Image,
    model,
    preprocess,
    device,
    fruit_type: str = "Tự động nhận diện",
    strict: bool = False,
    multi_fruit="auto"
):
    """
    Hybrid AI:
    1) Chạy EfficientNetV2B0 (TTA 4 góc) để nhận diện chính xác loại quả & xác suất tươi/hỏng.
    2) Truyền đúng loại quả vào nhánh OpenCV (GrabCut + HSV/LAB + Contour) để đo vùng thâm/mốc.
    3) Tổng hợp 70% Deep Learning + 30% OpenCV Surface Score.
    """
    rgb_image = image.convert("RGB")
    class_names = preprocess if isinstance(preprocess, (list, tuple)) else DEFAULT_CLASS_NAMES

    # 1. Suy luận Deep Learning bằng EfficientNetV2B0 (TTA 4 góc)
    probs = _predict_probs_tta(model, rgb_image)

    top3_idx = np.argsort(probs)[::-1][:3]
    top3 = [(class_names[int(i)], round(float(probs[int(i)]) * 100.0, 1)) for i in top3_idx]

    fresh_total = sum(float(probs[i]) for i, c in enumerate(class_names) if c.lower().startswith("fresh")) * 100.0
    rotten_total = sum(float(probs[i]) for i, c in enumerate(class_names) if c.lower().startswith("rotten")) * 100.0

    manual_key = _normalize_fruit_key(fruit_type) if fruit_type != "Tự động nhận diện" else None

    if manual_key:
        idx_f = next(
            (i for i, c in enumerate(class_names)
             if c.lower().startswith("fresh") and _normalize_fruit_key(c) == manual_key),
            None
        )
        idx_r = next(
            (i for i, c in enumerate(class_names)
             if c.lower().startswith("rotten") and _normalize_fruit_key(c) == manual_key),
            None
        )
        if idx_f is not None and idx_r is not None:
            pf, pr = float(probs[idx_f]), float(probs[idx_r])
            pair_sum = pf + pr + 1e-8
            is_fresh_pred = pf >= pr
            status_raw = "Fresh" if is_fresh_pred else "Rotten"
            raw_label = class_names[idx_f if is_fresh_pred else idx_r]
            fruit_key = manual_key
            confidence = int(round(max(pf, pr) / pair_sum * 100.0))
            ai_fresh_score = (pf / pair_sum) * 100.0
            rotten_prob = (pr / pair_sum) * 100.0
        else:
            pred_idx = int(np.argmax(probs))
            raw_label = class_names[pred_idx]
            status_raw, fruit_key = _parse_class_label(raw_label)
            is_fresh_pred = (status_raw == "Fresh")
            confidence = int(round(float(probs[pred_idx]) * 100.0))
            ai_fresh_score = fresh_total if is_fresh_pred else max(0.0, 100.0 - rotten_total)
            rotten_prob = rotten_total
    else:
        pred_idx = int(np.argmax(probs))
        raw_label = class_names[pred_idx]
        status_raw, fruit_key = _parse_class_label(raw_label)
        is_fresh_pred = (status_raw == "Fresh")
        confidence = int(round(float(probs[pred_idx]) * 100.0))

        # Tính xác suất tươi riêng trên đúng cặp Fresh/Rotten của quả nhận diện được
        idx_f = next(
            (i for i, c in enumerate(class_names)
             if c.lower().startswith("fresh") and _normalize_fruit_key(c) == fruit_key),
            None
        )
        idx_r = next(
            (i for i, c in enumerate(class_names)
             if c.lower().startswith("rotten") and _normalize_fruit_key(c) == fruit_key),
            None
        )
        if idx_f is not None and idx_r is not None:
            pf, pr = float(probs[idx_f]), float(probs[idx_r])
            pair_sum = pf + pr + 1e-8
            ai_fresh_score = (pf / pair_sum) * 100.0
            rotten_prob = (pr / pair_sum) * 100.0
        else:
            ai_fresh_score = fresh_total if is_fresh_pred else max(0.0, 100.0 - rotten_total)
            rotten_prob = rotten_total

    detected_fruit = FRUIT_DISPLAY_MAP.get(
        fruit_key,
        fruit_type if fruit_type != "Tự động nhận diện" else f"❓ {raw_label}"
    )

    # 2. Phân tích định lượng bề mặt bằng OpenCV (truyền đúng loại quả vừa nhận diện)
    cv_stats = analyze_opencv_features(
        rgb_image,
        fruit_hint=fruit_key,
        multi_fruit=multi_fruit
    )
    brown_ratio = cv_stats["brown_ratio"]
    dark_ratio = cv_stats["dark_ratio"]
    mold_ratio = cv_stats["mold_ratio"]
    total_defect_ratio = cv_stats["total_defect_ratio"]
    max_defect_ratio = cv_stats["max_defect_ratio"]
    num_defects = cv_stats["num_defects"]
    surface_score = cv_stats["surface_score"]
    fruit_count = cv_stats["fruit_count"]
    per_fruit = cv_stats["per_fruit"]

    # 3. Điểm Độ Tươi Tổng Hợp: 70% EfficientNetV2B0 + 30% OpenCV Surface Score
    freshness_index = int(np.clip(round(0.70 * ai_fresh_score + 0.30 * surface_score), 1, 100))

    conf_threshold = 85 if strict else 65
    brown_limit = 14.0 if strict else 22.0
    mold_limit = 3.0 if strict else 6.0

    # Đánh giá sắc tố & bề mặt chi tiết
    if cv_stats["mean_sat"] >= 110 and brown_ratio < 10:
        color_eval = "Tươi sáng, sắc tố bão hòa tốt"
    elif brown_ratio < 20:
        color_eval = "Khá đồng đều, có điểm sẫm nhẹ"
    else:
        color_eval = "Sẫm màu, biến đổi sắc tố rõ rệt"

    if surface_score >= 82:
        surface_eval = f"Căng mịn, khỏe khoắn ({surface_score}/100 điểm)"
    elif surface_score >= 60:
        surface_eval = f"Có vết thâm/nhăn nhẹ ({surface_score}/100 điểm)"
    else:
        surface_eval = f"Nhiều vùng thâm/dập nát ({surface_score}/100 điểm)"

    base_result = {
        "raw_label": raw_label,
        "top3": top3,
        "fruit": detected_fruit,
        "confidence": confidence,
        "freshness_index": freshness_index,
        "surface_score": surface_score,
        "color": color_eval,
        "surface": surface_eval,
        "brown_ratio": brown_ratio,
        "dark_ratio": dark_ratio,
        "mold_ratio": mold_ratio,
        "total_defect_ratio":total_defect_ratio,
        "max_defect_ratio": max_defect_ratio,
        "num_defects": num_defects,
        "fruit_count": fruit_count,
        "per_fruit": per_fruit,
        "visual_analysis": cv_stats["visual_analysis"],
    }

    # 4. Phân tầng quyết định cuối cùng & tư vấn theo đúng loại quả
    meta = FRUIT_ADVICE_MAP.get(fruit_key)

    if status_raw == "Other" or confidence < 50:
        status = "Cần kiểm tra"
        is_fresh = False
        preservation = "Không xác định"
        advice = "Ảnh có độ tự tin thấp hoặc không thuộc 6 loại quả mô hình đã học (Táo, Chuối, Nho, Xoài, Cam, Dâu tây)."
        culinary = "Vui lòng chụp rõ quả hơn dưới ánh sáng đều và thử lại."
    elif is_fresh_pred and confidence >= conf_threshold and brown_ratio < brown_limit and mold_ratio < mold_limit:
        status = "Tươi"
        is_fresh = True
        preservation = meta["fresh_preserve"] if meta else "5 - 7 ngày (Ngăn mát 2°C – 4°C)"
        advice = meta["fresh_advice"] if meta else "Hoa quả đạt độ tươi chuẩn, vỏ căng và tỷ lệ vùng sẫm màu thấp."
        culinary = meta["fresh_culinary"] if meta else "Thưởng thức tươi trực tiếp, làm salad hoặc ép lạnh."
    elif is_fresh_pred or (freshness_index >= 48 and rotten_prob < 75):
        status = "Cần kiểm tra"
        is_fresh = False
        preservation = meta["warn_preserve"] if meta else "1 - 3 ngày (Ưu tiên dùng sớm)"
        advice = meta["warn_advice"] if meta else f"Phát hiện {brown_ratio}% diện tích vỏ sẫm màu. Nên kiểm tra bằng tay và ưu tiên dùng sớm."
        culinary = meta["warn_culinary"] if meta else "Thích hợp xay sinh tố, làm sữa chua dầm hoặc nướng bánh."
    else:
        status = "Kém tươi"
        is_fresh = False
        preservation = meta["rotten_preserve"] if meta else "Dùng ngay / Loại bỏ phần hỏng"
        advice = meta["rotten_advice"] if meta else "Phát hiện dấu hiệu hư hỏng hoặc thâm nhũn rõ rệt. Cần loại bỏ phần hỏng trước khi sử dụng."
        culinary = meta["rotten_culinary"] if meta else "Không khuyến nghị chế biến nếu đã hỏng nặng hoặc có mùi lạ."

    return {
        **base_result,
        "status": status,
        "is_fresh": is_fresh,
        "preservation": preservation,
        "advice": advice,
        "culinary": culinary,
    }

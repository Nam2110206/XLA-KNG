import os
import json
import urllib.request
from urllib.parse import urlparse

import cv2
import numpy as np
from PIL import Image
import tensorflow as tf

# Nạp tùy chọn Ultralytics YOLO (không gây lỗi nếu môi trường chưa cài)
YOLO_IMPORT_ERR = ""
try:
    from ultralytics import YOLO
    HAS_YOLO = True
except Exception as e:
    YOLO = None
    HAS_YOLO = False
    YOLO_IMPORT_ERR = str(e)

# =========================================================
# CẤU HÌNH ĐƯỜNG DẪN MODEL & NHÃN (EFFICIENTNETV2B0 + YOLOV8)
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
# Dual-YOLO: tách riêng danh sách model Custom và model COCO (yolov8n.pt)
ENABLE_DUAL_YOLO = True
YOLO_CUSTOM_CANDIDATES = [
    os.path.join("models", "fruit_yolo_best.pt"),
    os.path.join("models", "best.1.pt"),
    os.path.join("models", "best.pt"),
    "fruit_yolo_best.pt",
    "best.1.pt",
    "best.pt",
]
YOLO_COCO_CANDIDATES = [
    os.path.join("models", "yolov8n.pt"),
    "yolov8n.pt",
]
# Giữ tương thích ngược nếu script khác import YOLO_CANDIDATES
YOLO_CANDIDATES = YOLO_CUSTOM_CANDIDATES + YOLO_COCO_CANDIDATES

# Luật gộp Dual-YOLO
DUAL_YOLO_IOU_THR = 0.45            # IoU > 0.45 coi là chồng lấn cùng 1 quả
DUAL_YOLO_OVERRIDE_CONF = 35.0      # Custom >= 35% sẽ loại bỏ box COCO đè lên
DUAL_YOLO_COCO_ALLOWED = {"apple", "banana", "orange"}

# Ưu tiên loài của YOLO Custom khi lệch với CNN:
# chỉ áp dụng khi YOLO Custom >= 55% VÀ (CNN < 80% hoặc YOLO tự tin hơn CNN)
TRUST_CUSTOM_YOLO_SPECIES = True
TRUST_CUSTOM_YOLO_MIN_CONF = 55.0
TRUST_CUSTOM_YOLO_CNN_MAX_CONF = 80.0

# Link tải trực tiếp từ GitHub Releases (repo Public).
# Nếu đã đẩy thẳng file vào thư mục models/ thì có thể để trống "".
MODEL_URL = "https://github.com/Nam2110206/XLA-KNG/releases/download/v1.0/fruit_efficientnetv2_best.1.keras"
LABELS_URL = "https://github.com/Nam2110206/XLA-KNG/releases/download/v1.0/class_names.json"
YOLO_URL = "https://github.com/Nam2110206/XLA-KNG/releases/download/v1.0/best.1.pt"

# Tự động tải yolov8n.pt (COCO) chạy song song cho táo/chuối/cam
AUTO_DOWNLOAD_YOLOV8N = True

IMG_SIZE = (224, 224)
NO_FRUIT_STATUS = "Không nhận dc ảnh"

# Ngưỡng phát hiện ảnh không có quả (dùng chung cho cả model 12 lớp và 13 lớp)
NO_FRUIT_MIN_CONF_PCT = 45.0     # Top-1 xác suất softmax tối thiểu (%)
NO_FRUIT_MAX_ENTROPY = 0.78      # Entropy chuẩn hóa tối đa (0 = rất chắc chắn, 1 = đoán mò)

DEFAULT_CLASS_NAMES = [
    "FreshApple", "FreshBanana", "FreshGrape",
    "FreshMango", "FreshOrange", "FreshStrawberry",
    "RottenApple", "RottenBanana", "RottenGrape",
    "RottenMango", "RottenOrange", "RottenStrawberry",
]

# Các tên lớp Non-Fruit được nhận diện tự động khi nâng cấp lên model 13 lớp
NON_FRUIT_CLASS_ALIASES = {
    "non_fruit", "nonfruit", "not_fruit", "notfruit", "other", "background",
}

# Các lớp phụ trong dataset (vd: Strawberry-Flower) cần bỏ qua ở YOLO Custom
CUSTOM_IGNORE_CLASS_ALIASES = {
    "flower", "leaf", "leaves", "stem", "bud", "blossom",
}

# Các nhãn không phải quả phổ biến trong COCO (khi dùng yolov8n.pt mặc định)
COCO_NON_FRUIT_LABELS = {
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "cat", "dog",
    "chair", "couch", "bed", "laptop", "mouse", "keyboard", "cell phone",
    "book", "tv", "bottle", "cup",
}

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
        "rotten_advice": "Phát hiện dấu hiệu dập nhũn hoặc mốc trắng/xám trên dâu tây. Nấm mốc dễ thấm sâu vào thịt quả mềm, nên bỏ.",
        "fresh_culinary": "Ăn tươi, trộn sữa chua Hy Lạp, trang trí bánh hoặc làm sinh tố.",
        "warn_culinary": "Cắt bỏ phần dập nhẹ, sên mứt dâu tây hoặc nấu siro dâu.",
        "rotten_culinary": "Không khuyến nghị chế biến thực phẩm khi dâu đã nhũn hoặc mốc.",
    },
}


# =========================================================
# PHẦN 1: MÔ HÌNH DEEP LEARNING (EFFICIENTNETV2B0 + YOLOV8)
# =========================================================
def _download_if_missing(url: str, save_path: str):
    if not url or os.path.exists(save_path):
        return

    parent = os.path.dirname(save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    tmp_path = f"{save_path}.tmp"
    try:
        urllib.request.urlretrieve(url, tmp_path)
        os.replace(tmp_path, save_path)
    except Exception as e:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise RuntimeError(f"Không thể tải file từ {url}: {e}") from e


def _is_non_fruit_class(label: str) -> bool:
    """Nhận diện nhãn Non-Fruit khi mô hình được train 13 lớp."""
    norm = str(label or "").strip().lower().replace("-", "_").replace(" ", "_")
    return norm in NON_FRUIT_CLASS_ALIASES


def _is_custom_ignore_class(label: str) -> bool:
    """Bỏ qua các lớp phụ như hoa/lá/cuống nếu còn sót trong model YOLO Custom."""
    norm = str(label or "").strip().lower().replace("-", "_").replace(" ", "_")
    return norm in CUSTOM_IGNORE_CLASS_ALIASES


def _normalize_fruit_key(raw_name: str):
    """Chuẩn hóa mọi biến thể tên quả (FreshApple, apples, 🍎 Táo...) về 1 trong 6 khóa chuẩn."""
    if not raw_name:
        return None
    low = str(raw_name).lower()
    if "apple" in low or "táo" in low:
        return "apple"
    if "banana" in low or "chuối" in low or "pisang" in low:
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
    if _is_non_fruit_class(label):
        return "NonFruit", None
    low = str(label).lower()
    if low.startswith("fresh"):
        return "Fresh", _normalize_fruit_key(label[5:]) or label[5:]
    if low.startswith("rotten"):
        return "Rotten", _normalize_fruit_key(label[6:]) or label[6:]
    return "Other", label


def _detect_if_custom_yolo(yolo_model) -> bool:
    """Phân biệt YOLO custom (train riêng cho hoa quả) với yolov8n.pt (COCO 80 lớp)."""
    names = yolo_model.names
    if isinstance(names, dict):
        name_list = [str(v).lower() for v in names.values()]
    else:
        name_list = [str(v).lower() for v in names]
    return len(name_list) <= 20


def load_freshness_model(device=None, enable_yolo=True):
    """
    Nạp mô hình EfficientNetV2B0 (.keras), danh sách nhãn (12 hoặc 13 lớp)
    và cặp Dual-YOLO: Custom (best.1.pt) + COCO (yolov8n.pt).
    Trả về tuple 3 phần tử (model_bundle, class_names, device_name) tương thích app.py.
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

    cnn_model = tf.keras.models.load_model(model_path, compile=False)

    yolo_custom = None
    yolo_custom_name = ""
    yolo_custom_status = "disabled"

    yolo_coco = None
    yolo_coco_name = ""
    yolo_coco_status = "disabled"

    if enable_yolo:
        if not HAS_YOLO:
            err_msg = (
                f"missing_ultralytics ({YOLO_IMPORT_ERR})"
                if YOLO_IMPORT_ERR
                else "missing_ultralytics"
            )
            yolo_custom_status = err_msg
            yolo_coco_status = err_msg
        else:
            # --- 1) Nạp model YOLO Custom (ưu tiên best.1.pt theo YOLO_URL) ---
            url_fname = os.path.basename(urlparse(YOLO_URL).path) if YOLO_URL else ""
            custom_candidates = list(YOLO_CUSTOM_CANDIDATES)
            if url_fname.lower().endswith(".pt"):
                url_local = os.path.join("models", url_fname)
                if url_local not in custom_candidates:
                    custom_candidates.insert(1, url_local)

            custom_path = next((p for p in custom_candidates if os.path.exists(p)), None)
            if custom_path is None and YOLO_URL:
                target_name = url_fname if url_fname.lower().endswith(".pt") else "fruit_yolo_best.pt"
                target_custom = os.path.join("models", target_name)
                try:
                    _download_if_missing(YOLO_URL, target_custom)
                    custom_path = target_custom
                except Exception as e:
                    yolo_custom_status = f"download_error: {e}"

            if custom_path and os.path.exists(custom_path):
                try:
                    loaded_custom = YOLO(custom_path)
                    if _detect_if_custom_yolo(loaded_custom):
                        yolo_custom = loaded_custom
                        yolo_custom_name = os.path.basename(custom_path)
                        yolo_custom_status = "ok"
                    else:
                        # Phòng trường hợp vô tình đặt nhầm yolov8n.pt (80 lớp) vào vị trí custom
                        yolo_coco = loaded_custom
                        yolo_coco_name = os.path.basename(custom_path)
                        yolo_coco_status = "ok"
                        yolo_custom_status = "not_custom_model"
                except Exception as e:
                    yolo_custom = None
                    yolo_custom_status = f"load_error: {e}"
            elif yolo_custom_status == "disabled":
                yolo_custom_status = "not_found"

            # --- 2) Nạp model YOLO COCO (yolov8n.pt) chạy song song ---
            if yolo_coco is None and (ENABLE_DUAL_YOLO or yolo_custom is None):
                coco_path = next((p for p in YOLO_COCO_CANDIDATES if os.path.exists(p)), None)
                if coco_path and os.path.exists(coco_path):
                    try:
                        yolo_coco = YOLO(coco_path)
                        yolo_coco_name = os.path.basename(coco_path)
                        yolo_coco_status = "ok"
                    except Exception as e:
                        yolo_coco = None
                        yolo_coco_status = f"load_error: {e}"
                elif AUTO_DOWNLOAD_YOLOV8N:
                    try:
                        os.makedirs("models", exist_ok=True)
                        auto_path = os.path.join("models", "yolov8n.pt")
                        yolo_coco = YOLO(auto_path)
                        yolo_coco_name = "yolov8n.pt"
                        yolo_coco_status = "ok"
                    except Exception:
                        try:
                            yolo_coco = YOLO("yolov8n.pt")
                            yolo_coco_name = "yolov8n.pt"
                            yolo_coco_status = "ok"
                        except Exception as e:
                            yolo_coco = None
                            yolo_coco_status = f"download_error: {e}"
                else:
                    yolo_coco_status = "not_found"

    if yolo_custom is not None or yolo_coco is not None:
        yolo_status = "ok"
    elif not enable_yolo:
        yolo_status = "disabled"
    elif not HAS_YOLO:
        yolo_status = yolo_custom_status
    else:
        yolo_status = f"custom={yolo_custom_status}; coco={yolo_coco_status}"

    gpus = tf.config.list_physical_devices("GPU")
    device_name = "GPU" if gpus else "CPU"
    model_bundle = {
        "cnn": cnn_model,
        # Khóa Dual-YOLO mới
        "yolo_custom": yolo_custom,
        "yolo_custom_name": yolo_custom_name,
        "yolo_custom_status": yolo_custom_status,
        "yolo_coco": yolo_coco,
        "yolo_coco_name": yolo_coco_name,
        "yolo_coco_status": yolo_coco_status,
        # Giữ tương thích ngược với code cũ đọc khóa "yolo"
        "yolo": yolo_custom if yolo_custom is not None else yolo_coco,
        "yolo_is_custom": yolo_custom is not None,
        "yolo_name": yolo_custom_name if yolo_custom is not None else yolo_coco_name,
        "yolo_status": yolo_status,
    }
    return model_bundle, class_names, device_name


def _predict_batch_tta(cnn_model, pil_crops) -> np.ndarray:
    """
    Suy luận EfficientNetV2B0 theo lô cho 1 hoặc nhiều quả trong 1 lần gọi model.predict().
    - 1 quả: TTA 4 góc lật để tối đa hóa độ chính xác.
    - Nhiều quả: TTA 2 góc lật (gốc + lật ngang) để tối ưu tốc độ.
    Lưu ý: Giữ nguyên pixel trong dải [0, 255] vì model đã bật include_preprocessing=True.
    """
    n_crops = len(pil_crops)
    if n_crops == 0:
        return np.empty((0, 0), dtype=np.float32)

    tta_views = 4 if n_crops == 1 else 2
    batch_list = []

    for rgb_image in pil_crops:
        img_224 = rgb_image.resize(IMG_SIZE, Image.Resampling.BILINEAR)
        arr = np.array(img_224, dtype=np.float32)
        if tta_views == 4:
            batch_list.extend([
                arr,
                np.fliplr(arr),
                np.flipud(arr),
                np.fliplr(np.flipud(arr)),
            ])
        else:
            batch_list.extend([
                arr,
                np.fliplr(arr),
            ])

    batch = np.stack(batch_list, axis=0)
    preds = np.asarray(cnn_model.predict(batch, verbose=0), dtype=np.float32)
    preds = preds.reshape(n_crops, tta_views, -1)
    return np.mean(preds, axis=1)


def _predict_probs_tta(model, rgb_image: Image.Image) -> np.ndarray:
    """Giữ tương thích ngược: suy luận 1 ảnh bằng TTA 4 góc."""
    cnn_model = model["cnn"] if isinstance(model, dict) else model
    return _predict_batch_tta(cnn_model, [rgb_image])[0]


def _tinh_entropy_chuan_hoa(probs: np.ndarray) -> float:
    """Tính entropy Shannon chuẩn hóa về [0, 1] để nhận diện ảnh ngoài phân bố."""
    if probs is None or len(probs) <= 1:
        return 0.0
    p = np.asarray(probs, dtype=np.float64)
    total = float(np.sum(p))
    if total <= 0:
        return 1.0
    p = np.clip(p / total, 1e-12, 1.0)
    entropy = -float(np.sum(p * np.log(p)))
    return entropy / float(np.log(len(p)))


def _interpret_probs(probs: np.ndarray, class_names, manual_key=None):
    """
    Giải mã vector xác suất softmax (tương thích cả model 12 lớp hiện tại và 13 lớp có NonFruit).
    """
    raw_max_prob_pct = float(np.max(probs)) * 100.0
    norm_entropy = _tinh_entropy_chuan_hoa(probs)
    top3_idx = np.argsort(probs)[::-1][:3]
    top3 = [(class_names[int(i)], round(float(probs[int(i)]) * 100.0, 1)) for i in top3_idx]

    pred_idx = int(np.argmax(probs))
    top_label = class_names[pred_idx]

    # Cổng chặn trực tiếp lớp NonFruit (khi model đã được train 13 lớp)
    if _is_non_fruit_class(top_label):
        return {
            "is_valid_fruit": False,
            "reason": "Mô hình phân loại đối tượng không phải hoa quả (NonFruit).",
            "raw_label": top_label,
            "top3": top3,
            "raw_max_prob_pct": raw_max_prob_pct,
            "norm_entropy": norm_entropy,
        }

    # Cổng chặn ngoài phân bố OOD (hiệu quả cho cả model 12 lớp và 13 lớp)
    if raw_max_prob_pct < NO_FRUIT_MIN_CONF_PCT or norm_entropy > NO_FRUIT_MAX_ENTROPY:
        return {
            "is_valid_fruit": False,
            "reason": "Không tìm thấy hoa quả rõ ràng hoặc ảnh không thuộc 6 loại quả hỗ trợ.",
            "raw_label": top_label,
            "top3": top3,
            "raw_max_prob_pct": raw_max_prob_pct,
            "norm_entropy": norm_entropy,
        }

    fresh_total = sum(float(probs[i]) for i, c in enumerate(class_names) if c.lower().startswith("fresh")) * 100.0
    rotten_total = sum(float(probs[i]) for i, c in enumerate(class_names) if c.lower().startswith("rotten")) * 100.0

    status_raw, auto_fruit_key = _parse_class_label(top_label)
    if status_raw in ("Other", "NonFruit"):
        return {
            "is_valid_fruit": False,
            "reason": "Nhãn dự đoán không thuộc nhóm hoa quả hỗ trợ.",
            "raw_label": top_label,
            "top3": top3,
            "raw_max_prob_pct": raw_max_prob_pct,
            "norm_entropy": norm_entropy,
        }

    target_key = manual_key or auto_fruit_key
    idx_f = next(
        (i for i, c in enumerate(class_names)
         if c.lower().startswith("fresh") and _normalize_fruit_key(c) == target_key),
        None
    )
    idx_r = next(
        (i for i, c in enumerate(class_names)
         if c.lower().startswith("rotten") and _normalize_fruit_key(c) == target_key),
        None
    )

    if idx_f is not None and idx_r is not None:
        pf, pr = float(probs[idx_f]), float(probs[idx_r])
        pair_sum = pf + pr + 1e-8
        is_fresh_pred = pf >= pr
        raw_label = class_names[idx_f if is_fresh_pred else idx_r]
        confidence = (
            int(round((max(pf, pr) / pair_sum) * 100.0))
            if manual_key
            else int(round(raw_max_prob_pct))
        )
        ai_fresh_score = (pf / pair_sum) * 100.0
        rotten_prob = (pr / pair_sum) * 100.0
    else:
        is_fresh_pred = (status_raw == "Fresh")
        raw_label = top_label
        confidence = int(round(raw_max_prob_pct))
        ai_fresh_score = fresh_total if is_fresh_pred else max(0.0, 100.0 - rotten_total)
        rotten_prob = rotten_total

    return {
        "is_valid_fruit": True,
        "reason": "",
        "fruit_key": target_key,
        "raw_label": raw_label,
        "is_fresh_pred": is_fresh_pred,
        "confidence": confidence,
        "ai_fresh_score": ai_fresh_score,
        "rotten_prob": rotten_prob,
        "raw_max_prob_pct": raw_max_prob_pct,
        "norm_entropy": norm_entropy,
        "top3": top3,
    }


# =========================================================
# PHẦN 2: KIỂM TRA ẢNH RỖNG & TẠO PHẢN HỒI KHI KHÔNG CÓ QUẢ
# =========================================================
def _kiem_tra_anh_rong(rgb_image: Image.Image):
    """
    Phát hiện sớm ảnh không hợp lệ hoặc hoàn toàn rỗng (màu đơn sắc, trắng/đen toàn bộ).
    Trả về (is_empty: bool, reason: str).
    """
    if rgb_image is None:
        return True, "Không đọc được dữ liệu ảnh đầu vào."

    w, h = rgb_image.size
    if min(w, h) < 20:
        return True, "Kích thước ảnh quá nhỏ để phân tích hoa quả."

    arr_rgb = np.array(rgb_image, dtype=np.uint8)
    if arr_rgb.size == 0:
        return True, "Ảnh đầu vào bị rỗng."

    anh_bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
    anh_hsv = cv2.cvtColor(anh_bgr, cv2.COLOR_BGR2HSV)
    anh_gray = cv2.cvtColor(anh_bgr, cv2.COLOR_BGR2GRAY)

    std_gray = float(np.std(anh_gray))
    mean_s = float(np.mean(anh_hsv[:, :, 1]))
    mean_v = float(np.mean(anh_hsv[:, :, 2]))

    if std_gray < 8.0:
        return True, "Ảnh gần như một màu đồng nhất, không có quả nào trong khung hình."
    if mean_v < 12.0:
        return True, "Ảnh quá tối hoặc toàn màu đen, không nhận diện được quả."
    if mean_v > 248.0 and mean_s < 12.0:
        return True, "Ảnh trắng trống, không phát hiện quả nào trong khung hình."

    return False, ""


def _tao_anh_canh_bao_khong_qua(rgb_image):
    """Tạo ảnh minh họa khi không phát hiện được quả (làm tối ảnh và kẻ khung đỏ)."""
    if rgb_image is None:
        canvas = np.full((260, 360, 3), 245, dtype=np.uint8)
        cv2.rectangle(canvas, (6, 6), (353, 253), (180, 30, 30), 4)
        cv2.putText(
            canvas,
            "KHONG NHAN DC ANH",
            (48, 136),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (163, 29, 24),
            2,
            cv2.LINE_AA,
        )
        return Image.fromarray(canvas)

    img_rgb = np.array(rgb_image.convert("RGB"), dtype=np.uint8)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    anh_nho = tien_xu_ly_anh(img_bgr, kich_thuoc=360)
    h, w = anh_nho.shape[:2]

    vis = (cv2.cvtColor(anh_nho, cv2.COLOR_BGR2RGB).astype(np.float32) * 0.42).astype(np.uint8)
    cv2.rectangle(vis, (3, 3), (w - 4, h - 4), (220, 40, 40), 4)

    text = "KHONG NHAN DC ANH"
    font_scale = max(0.48, min(0.75, w / 460.0))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
    tx = max(8, (w - tw) // 2)
    ty = max(th + 12, (h + th) // 2)

    cv2.rectangle(
        vis,
        (max(0, tx - 10), max(0, ty - th - 10)),
        (min(w, tx + tw + 10), min(h, ty + 10)),
        (163, 29, 24),
        -1,
    )
    cv2.putText(vis, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)
    return Image.fromarray(vis)


def _tao_ket_qua_khong_nhan_duoc_anh(
    rgb_image,
    reason: str = "",
    raw_label: str = "",
    top3=None,
    confidence: int = 0,
    yolo_status: str = "",
    yolo_custom_status: str = "",
    yolo_coco_status: str = "",
):
    detail_advice = (
        f"{NO_FRUIT_STATUS}. {reason} "
        "Vui lòng đặt rõ 1 trong 6 loại quả (Táo, Chuối, Nho, Xoài, Cam, Dâu tây) ở giữa khung hình, đủ ánh sáng và thử lại."
    ).strip()

    return {
        "raw_label": raw_label,
        "top3": top3 or [],
        "fruit": "Không xác định",
        "status": NO_FRUIT_STATUS,
        "is_fresh": False,
        "confidence": int(confidence),
        "freshness_index": 0,
        "surface_score": 0,
        "color": "Không phát hiện quả",
        "surface": "Không phát hiện bề mặt quả hợp lệ",
        "brown_ratio": 0.0,
        "dark_ratio": 0.0,
        "mold_ratio": 0.0,
        "total_defect_ratio": 0.0,
        "max_defect_ratio": 0.0,
        "num_defects": 0,
        "fruit_count": 0,
        "per_fruit": [],
        "preservation": "Không áp dụng",
        "advice": detail_advice,
        "culinary": "Chưa có gợi ý chế biến do không phát hiện được quả.",
        "detector": "Không phát hiện quả",
        "used_yolo": False,
        "yolo_status": yolo_status,
        "yolo_custom_status": yolo_custom_status,
        "yolo_coco_status": yolo_coco_status,
        "visual_analysis": _tao_anh_canh_bao_khong_qua(rgb_image),
    }


# =========================================================
# PHẦN 3: PIPELINE XỬ LÝ ẢNH OPENCV (YOLO + GRABCUT + 6 LOẠI QUẢ)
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


def _la_nen_don_dieu(anh_hsv, anh_lab) -> bool:
    """Kiểm tra xem khung hình có quá phẳng/ít đối tượng nổi bật hay không (tường trơn, bàn trống...)."""
    l_vals = anh_lab[:, :, 0]
    a_vals = anh_lab[:, :, 1]
    b_vals = anh_lab[:, :, 2]
    s_vals = anh_hsv[:, :, 1]

    if (
        float(np.std(l_vals)) < 14.0
        and float(np.std(a_vals)) < 7.0
        and float(np.std(b_vals)) < 7.0
        and float(np.std(s_vals)) < 18.0
    ):
        return True

    l_span = float(np.percentile(l_vals, 95) - np.percentile(l_vals, 5))
    s_span = float(np.percentile(s_vals, 95) - np.percentile(s_vals, 5))
    if l_span < 30.0 and s_span < 18.0:
        return True

    return False


def _uoc_luong_khung_grabcut(anh_hsv, multi_fruit=False):
    h, w = anh_hsv.shape[:2]
    if multi_fruit:
        rect_mac_dinh = (int(w * 0.05), int(h * 0.05), int(w * 0.90), int(h * 0.90))
    else:
        rect_mac_dinh = (int(w * 0.08), int(h * 0.08), int(w * 0.84), int(h * 0.84))

    # Loại nhẹ nền trời xanh sáng (không trùng màu 6 loại quả mục tiêu) khi ước lượng khung
    H = anh_hsv[:, :, 0]
    S = anh_hsv[:, :, 1]
    V = anh_hsv[:, :, 2]
    bau_troi = (H >= 95) & (H <= 130) & (S >= 35) & (V >= 150)

    kenh_s = S.copy()
    kenh_s[bau_troi] = 0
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
        if len(sat_vals) == 0 or float(np.mean(sat_vals)) < 30.0:
            return False

    return True


def phan_doan_nhieu_qua(anh, multi_fruit="auto", min_area_ratio=0.025, allow_empty=False):
    """
    Tách đối tượng quả khỏi nền bằng GrabCut + hình thái học.
    - multi_fruit=False : Chỉ giữ 1 quả lớn nhất.
    - multi_fruit=True  : Giữ tất cả các quả đặt rời nhau (>= min_area_ratio khung hình).
    - multi_fruit="auto": Tự nhận diện 1 hay nhiều quả, kèm lọc chống nhận nhầm nền tạp.
    - allow_empty=True  : Trả về [] nếu thực sự không tìm thấy quả nào (thay vì lấy cả ảnh).
    """
    h, w = anh.shape[:2]
    anh_hsv = cv2.cvtColor(anh, cv2.COLOR_BGR2HSV)
    anh_lab = cv2.cvtColor(anh, cv2.COLOR_BGR2LAB)

    nen_trang = (anh_hsv[:, :, 1] < 25) & (anh_hsv[:, :, 2] > 235)
    nen_den = anh_hsv[:, :, 2] < 12
    is_clean_bg = float(np.mean(nen_trang)) > 0.15
    empty_return = [] if allow_empty else [np.ones((h, w), dtype=np.uint8) * 255]

    if not is_clean_bg and allow_empty and _la_nen_don_dieu(anh_hsv, anh_lab):
        return []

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
            if allow_empty:
                return []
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
                if allow_empty and not _loc_cum_qua_hop_le(cnt_max, anh_hsv, is_clean_bg):
                    return []
                mask_one = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(mask_one, [cnt_max], -1, 255, thickness=cv2.FILLED)
                return [mask_one]
        return empty_return

    mask_raw = cv2.morphologyEx(
        mask_raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    mask_raw = cv2.morphologyEx(
        mask_raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )

    contours, _ = cv2.findContours(mask_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return empty_return

    min_area = h * w * min_area_ratio
    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= min_area:
            candidates.append((area, cnt))

    if not candidates:
        return empty_return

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
            if allow_empty and len(valid_items) == 0 and not _loc_cum_qua_hop_le(cnt, anh_hsv, is_clean_bg):
                continue
        else:
            if not is_clean_bg and not _loc_cum_qua_hop_le(cnt, anh_hsv, is_clean_bg):
                continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        valid_items.append((y, x, cnt))

    if not valid_items:
        if allow_empty:
            return []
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


def _calc_iou(box_a, box_b) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def _detect_candidates_yolo(
    anh_bgr,
    yolo_model,
    yolo_is_custom=False,
    conf=0.28,
    multi_fruit="auto",
    allowed_fruits=None,
    source_tag="custom",
):
    """
    Phát hiện từng đối tượng quả bằng YOLOv8, lọc trùng IoU > 0.65
    và ghi nhận tín hiệu non-fruit rõ rệt.
    """
    h, w = anh_bgr.shape[:2]
    frame_area = float(h * w)
    results = yolo_model.predict(source=anh_bgr, conf=conf, verbose=False)
    if not results or len(results[0].boxes) == 0:
        return [], False

    raw_candidates = []
    strong_non_fruit = False

    for box in results[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int).tolist()
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        bw, bh = x2 - x1, y2 - y1
        area_ratio = (bw * bh) / frame_area
        if bw < 16 or bh < 16 or area_ratio < 0.015:
            continue

        cls_id = int(box.cls[0])
        yolo_label = str(yolo_model.names[cls_id])
        yolo_conf = float(box.conf[0])
        low_label = yolo_label.lower()

        if yolo_is_custom:
            if _is_custom_ignore_class(low_label):
                continue
            if _is_non_fruit_class(low_label):
                if yolo_conf >= 0.65 and area_ratio >= 0.30:
                    strong_non_fruit = True
                continue
            yolo_fruit = _normalize_fruit_key(low_label)  # None nếu train 1 lớp "fruit"
        else:
            yolo_fruit = _normalize_fruit_key(low_label)
            if yolo_fruit is None:
                if low_label in COCO_NON_FRUIT_LABELS and yolo_conf >= 0.65 and area_ratio >= 0.35:
                    strong_non_fruit = True
                continue
            if allowed_fruits is not None and yolo_fruit not in allowed_fruits:
                continue

        raw_candidates.append({
            "bbox": (x1, y1, x2, y2),
            "area": bw * bh,
            "yolo_label": yolo_label,
            "yolo_fruit": yolo_fruit,
            "yolo_conf": round(yolo_conf * 100.0, 1),
            "yolo_source": source_tag,
        })

    # Lọc trùng box nội bộ trong cùng 1 model (IoU > 0.65)
    raw_candidates.sort(key=lambda d: d["yolo_conf"], reverse=True)
    kept = []
    for cand in raw_candidates:
        if all(_calc_iou(cand["bbox"], k["bbox"]) <= 0.65 for k in kept):
            kept.append(cand)

    if not kept:
        return [], strong_non_fruit

    if multi_fruit is False:
        kept = [max(kept, key=lambda d: (d["area"], d["yolo_conf"]))]
    else:
        row_step = max(40, h // 4)
        kept.sort(key=lambda d: (d["bbox"][1] // row_step, d["bbox"][0]))

    return kept, strong_non_fruit


def _merge_dual_yolo_boxes(
    custom_boxes,
    coco_boxes,
    frame_h: int,
    multi_fruit="auto",
    iou_thr: float = DUAL_YOLO_IOU_THR,
    override_conf: float = DUAL_YOLO_OVERRIDE_CONF,
):
    """
    Gộp box từ YOLO Custom và YOLO COCO:
    - Nếu box COCO trùng box Custom (IoU > iou_thr) và Custom >= override_conf: ưu tiên Custom.
    - Nếu cùng vị trí (IoU > 0.65) nhưng Custom yếu (< override_conf): giữ box conf cao hơn để tránh đếm đôi.
    """
    merged = list(custom_boxes)
    for cb in coco_boxes:
        drop_coco = False
        replace_idx = None
        replace_iou = 0.0

        for idx, mb in enumerate(merged):
            if mb.get("yolo_source") != "custom":
                continue
            iou = _calc_iou(cb["bbox"], mb["bbox"])
            if iou > iou_thr and mb["yolo_conf"] >= override_conf:
                drop_coco = True
                break
            if iou > 0.65 and iou > replace_iou:
                if cb["yolo_conf"] > mb["yolo_conf"]:
                    replace_idx = idx
                    replace_iou = iou
                else:
                    drop_coco = True
                    break

        if drop_coco:
            continue
        if replace_idx is not None:
            merged[replace_idx] = cb
        else:
            merged.append(cb)

    if not merged:
        return []

    if multi_fruit is False:
        return [max(merged, key=lambda d: (d["area"], d["yolo_conf"]))]

    row_step = max(40, frame_h // 4)
    merged.sort(key=lambda d: (d["bbox"][1] // row_step, d["bbox"][0]))
    return merged


def _segment_fruit_inside_box(anh_bgr, bbox):
    """
    Chạy GrabCut cục bộ ngay bên trong Bounding Box của YOLO (mở rộng nhẹ viền 8%)
    rồi cắt gọn mask về đúng biên YOLO để tránh dính mép quả kế bên.
    """
    h, w = anh_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)

    pad_x = max(6, int(bw * 0.08))
    pad_y = max(6, int(bh * 0.08))
    rx1, ry1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    rx2, ry2 = min(w, x2 + pad_x), min(h, y2 + pad_y)

    roi = anh_bgr[ry1:ry2, rx1:rx2]
    rh, rw = roi.shape[:2]
    roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    nen_trang = (roi_hsv[:, :, 1] < 25) & (roi_hsv[:, :, 2] > 235)
    nen_den = roi_hsv[:, :, 2] < 12

    if float(np.mean(nen_trang)) > 0.15:
        local_mask = np.where(nen_trang | nen_den, 0, 255).astype(np.uint8)
    elif rh >= 5 and rw >= 5:
        gc_mask = np.zeros((rh, rw), np.uint8)
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        ix = max(1, min(rw - 3, x1 - rx1))
        iy = max(1, min(rh - 3, y1 - ry1))
        iw = max(2, min(rw - 1 - ix, bw))
        ih = max(2, min(rh - 1 - iy, bh))
        inner_rect = (ix, iy, iw, ih)
        try:
            cv2.grabCut(roi, gc_mask, inner_rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
            local_mask = np.where(
                (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
            ).astype(np.uint8)
        except Exception:
            local_mask = np.zeros((rh, rw), dtype=np.uint8)
        local_mask[nen_trang | nen_den] = 0
    else:
        local_mask = np.zeros((rh, rw), dtype=np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    local_mask = cv2.morphologyEx(local_mask, cv2.MORPH_CLOSE, kernel)
    local_mask = cv2.morphologyEx(local_mask, cv2.MORPH_OPEN, kernel)

    # Cắt gọn mask theo đúng khung chữ nhật YOLO để hạn chế lấn sang quả chạm cạnh
    bx1 = max(0, x1 - rx1)
    by1 = max(0, y1 - ry1)
    bx2 = min(rw, x2 - rx1)
    by2 = min(rh, y2 - ry1)
    if bx2 > bx1 and by2 > by1:
        box_clip = np.zeros((rh, rw), dtype=np.uint8)
        box_clip[by1:by2, bx1:bx2] = 255
        local_mask = cv2.bitwise_and(local_mask, box_clip)

    contours, _ = cv2.findContours(local_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    box_area = float(bw * bh)
    clean_local = np.zeros((rh, rw), dtype=np.uint8)

    if contours:
        cnt_max = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt_max) >= 0.20 * box_area:
            cv2.drawContours(clean_local, [cnt_max], -1, 255, thickness=cv2.FILLED)

    if np.count_nonzero(clean_local) < 0.20 * box_area:
        cx = (x1 - rx1) + bw // 2
        cy = (y1 - ry1) + bh // 2
        cv2.ellipse(
            clean_local,
            (cx, cy),
            (max(2, int(bw * 0.46)), max(2, int(bh * 0.46))),
            0, 0, 360, 255, -1,
        )

    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[ry1:ry2, rx1:rx2] = clean_local
    return full_mask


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


def _tao_mask_phan_tich_loi(mask_qua, loai_qua_norm, anh_hsv=None, anh_lab=None):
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

    # Dâu tây: loại bỏ đài lá xanh và cuống để không làm sai mốc vỏ khỏe hoặc báo mốc giả
    elif loai_qua_norm == "strawberry" and anh_hsv is not None and anh_lab is not None:
        H = anh_hsv[:, :, 0]
        S = anh_hsv[:, :, 1]
        A = anh_lab[:, :, 1]
        mask_la = ((H >= 30) & (H <= 95) & (S >= 30) & (A < 126)).astype(np.uint8) * 255
        mask_la = cv2.dilate(
            mask_la, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1
        )
        mask_con_lai = cv2.bitwise_and(mask_loi, cv2.bitwise_not(mask_la))
        if np.count_nonzero(mask_con_lai) >= 0.25 * np.count_nonzero(mask_loi):
            mask_loi = mask_con_lai

    return mask_loi


def _tinh_moc_vo_khoe_va_khong_gian_sang(anh_hsv, anh_lab, mask_loi):
    choi_sang = (anh_hsv[:, :, 2] > 238) & (anh_hsv[:, :, 1] < 38)
    choi_nhe = (anh_hsv[:, :, 2] > 225) & (anh_hsv[:, :, 1] < 32)

    # Loại thêm pixel khe tối sâu (V < 25) để không kéo tụt mốc sáng của chùm nho
    valid_mask = (mask_loi > 0) & (~choi_sang) & (anh_hsv[:, :, 2] >= 25)
    if np.count_nonzero(valid_mask) < 30:
        valid_mask = (mask_loi > 0) & (~choi_sang)
    if np.count_nonzero(valid_mask) < 30:
        valid_mask = mask_loi > 0
    if np.count_nonzero(valid_mask) == 0:
        return None

    v_ref = float(np.percentile(anh_hsv[:, :, 2][valid_mask], 75))
    s_ref = float(np.percentile(anh_hsv[:, :, 1][valid_mask], 75))
    l_ref = float(np.percentile(anh_lab[:, :, 0][valid_mask], 75))
    a_ref = float(np.percentile(anh_lab[:, :, 1][valid_mask], 75))
    b_ref = float(np.percentile(anh_lab[:, :, 2][valid_mask], 75))

    l_med = float(np.median(anh_lab[:, :, 0][valid_mask]))
    a_med = float(np.median(anh_lab[:, :, 1][valid_mask]))
    b_med = float(np.median(anh_lab[:, :, 2][valid_mask]))

    _, _, bw, bh = cv2.boundingRect(mask_loi)
    k_ref = max(1, min(bw, bh))
    k_blur = max(15, min(51, int(k_ref * 0.35) | 1))
    k_bh = max(9, min(25, int(k_ref * 0.18) | 1))

    L_raw = anh_lab[:, :, 0].astype(np.float32)
    L_filled = np.where(mask_loi > 0, L_raw, l_med).astype(np.float32)

    bg_illum = cv2.GaussianBlur(L_filled, (k_blur, k_blur), 0)
    L_norm = np.clip((L_filled / (bg_illum + 1e-5)) * 128.0, 0, 255).astype(np.float32)

    kernel_bh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bh, k_bh))
    blackhat = cv2.morphologyEx(L_filled.astype(np.uint8), cv2.MORPH_BLACKHAT, kernel_bh)

    # Làm mờ 5x5 trước Black-Hat để triệt hạt dâu tây và chấm li ti (lenticels) trên xoài
    L_smooth = cv2.GaussianBlur(L_filled, (5, 5), 0)
    blackhat_smooth = cv2.morphologyEx(L_smooth.astype(np.uint8), cv2.MORPH_BLACKHAT, kernel_bh)

    # Độ nhám cục bộ (std kênh L): phân biệt mốc bông sần với lớp phấn nho tự nhiên mịn
    l_mean = cv2.blur(L_filled, (7, 7))
    l_sq_mean = cv2.blur(L_filled * L_filled, (7, 7))
    l_std = np.sqrt(np.maximum(l_sq_mean - l_mean * l_mean, 0.0))

    return {
        "v_ref": v_ref,
        "s_ref": s_ref,
        "l_ref": l_ref,
        "a_ref": a_ref,
        "b_ref": b_ref,
        "l_med": l_med,
        "a_med": a_med,
        "b_med": b_med,
        "L_norm": L_norm,
        "blackhat": blackhat,
        "blackhat_smooth": blackhat_smooth,
        "l_std": l_std,
        "choi_sang": choi_sang,
        "choi_nhe": choi_nhe,
    }


def tao_mask_mau(anh, mask_qua, loai_qua=None):
    """Phát hiện vết thâm/nâu đặc thù theo từng loại trong 6 loại quả."""
    anh_hsv = cv2.cvtColor(anh, cv2.COLOR_BGR2HSV)
    anh_lab = cv2.cvtColor(anh, cv2.COLOR_BGR2LAB)

    loai_qua_norm = _chuan_hoa_loai_qua(loai_qua, anh_hsv, anh_lab, mask_qua)
    mask_loi = _tao_mask_phan_tich_loi(mask_qua, loai_qua_norm, anh_hsv, anh_lab)
    stats = _tinh_moc_vo_khoe_va_khong_gian_sang(anh_hsv, anh_lab, mask_loi)
    if stats is None:
        return np.zeros_like(mask_qua)

    H = anh_hsv[:, :, 0].astype(np.float32)
    S = anh_hsv[:, :, 1].astype(np.float32)
    V = anh_hsv[:, :, 2].astype(np.float32)
    L = anh_lab[:, :, 0].astype(np.float32)
    A = anh_lab[:, :, 1].astype(np.float32)
    B = anh_lab[:, :, 2].astype(np.float32)

    v_ref, s_ref = stats["v_ref"], stats["s_ref"]
    l_ref, a_ref, b_ref = stats["l_ref"], stats["a_ref"], stats["b_ref"]
    l_med, a_med = stats["l_med"], stats["a_med"]
    L_norm = stats["L_norm"]
    blackhat = stats["blackhat"]
    blackhat_smooth = stats["blackhat_smooth"]
    delta_ab = np.sqrt((A - a_ref) ** 2 + (B - b_ref) ** 2)

    open_size = 3
    close_size = 9

    if loai_qua_norm == "banana":
        mask_mau = (
            (mask_loi > 0) &
            ((L_norm < 108) | (blackhat > 22)) &
            (V < v_ref * 0.78) &
            (H >= 4) & (H <= 26) &
            (S >= 35)
        )
        close_size = 5
    elif loai_qua_norm == "orange":
        mask_mau = (
            (mask_loi > 0) &
            ((L_norm < 114) | (blackhat > 18)) &
            (V < v_ref * 0.86) &
            (L < l_ref * 0.92) &
            (H >= 8) & (H <= 32) &
            ((A < a_ref - 6) | (delta_ab > 20))
        )
    elif loai_qua_norm == "strawberry":
        # Thâm nhũn/nâu: tụt độ đỏ (A), tụt độ bão hòa và sụt sáng cục bộ (đã lọc hạt dâu)
        mask_mau = (
            (mask_loi > 0) &
            (
                ((L_norm < 105) & (V < v_ref * 0.72) & (A < a_ref - 10.0)) |
                ((blackhat_smooth > 20) & (L < l_ref * 0.76) & (S < s_ref * 0.82)) |
                ((H >= 8) & (H <= 28) & (L < l_ref * 0.82) & (S >= 30) & (A < a_ref - 16.0))
            )
        )
        close_size = 7
        open_size = 5
    elif loai_qua_norm == "grape":
        is_green_grape = (a_med < 126.0) and (l_med > 75.0)
        if is_green_grape:
            # Nho xanh thâm/nâu: ngả nâu (A tăng) và tối hơn vỏ xanh khỏe
            mask_mau = (
                (mask_loi > 0) & (V >= 22) &
                (
                    ((A > a_med + 7.0) & (L < l_ref * 0.85) & (S >= 25)) |
                    ((L_norm < 106) & (V < v_ref * 0.75) & (H >= 5) & (H <= 28) & (S >= 30))
                )
            )
        else:
            # Nho đỏ/tím/đen: tránh khe tối sâu (V < 22), bắt vết héo nâu hoặc sụt sáng cục bộ mạnh
            mask_mau = (
                (mask_loi > 0) & (V >= 22) &
                (
                    ((L_norm < 104) & (H >= 5) & (H <= 26) & (S >= 30) & (V < v_ref * 0.82)) |
                    ((blackhat_smooth > 24) & (L_norm < 100) & (V < v_ref * 0.75))
                )
            )
        close_size = 5
        open_size = 5
    elif loai_qua_norm == "mango":
        if a_med < 122.0:
            # Xoài xanh: thâm nâu làm tăng kênh A và giảm độ sáng L
            mask_mau = (
                (mask_loi > 0) &
                (
                    ((A > a_med + 6.0) & (L < l_ref * 0.86) & (L_norm < 112)) |
                    ((blackhat_smooth > 19) & (V < v_ref * 0.74) & (S < s_ref * 0.84))
                )
            )
        else:
            # Xoài vàng / má đỏ: bắt thán thư & thâm nâu nhưng bảo vệ má đỏ tươi sáng
            mask_mau = (
                (mask_loi > 0) &
                (
                    ((L_norm < 110) & (V < v_ref * 0.78) & (L < l_ref * 0.85) & (H >= 4) & (H <= 28) & (S >= 30)) |
                    ((blackhat_smooth > 19) & (V < v_ref * 0.74) & (S < s_ref * 0.82))
                )
            )
        close_size = 7
        open_size = 5
    else:
        # Táo
        mask_mau = (
            (mask_loi > 0) &
            ((L_norm < 112) | (blackhat > 18)) &
            (V < v_ref * 0.80) &
            (L < l_ref * 0.86) &
            (H >= 5) & (H <= 28) &
            (S >= 35)
        )

    mask_mau = mask_mau.astype(np.uint8) * 255
    mask_mau = cv2.morphologyEx(
        mask_mau, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    )
    mask_mau = cv2.morphologyEx(
        mask_mau, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size))
    )
    return mask_mau


def tao_mask_moc(anh, mask_qua, loai_qua=None):
    """Phát hiện nấm mốc cho Cam (trắng/xanh), Dâu tây (mốc xám Botrytis), Nho & Xoài (mốc trắng/xám)."""
    anh_hsv = cv2.cvtColor(anh, cv2.COLOR_BGR2HSV)
    anh_lab = cv2.cvtColor(anh, cv2.COLOR_BGR2LAB)

    loai_qua_norm = _chuan_hoa_loai_qua(loai_qua, anh_hsv, anh_lab, mask_qua)
    if loai_qua_norm not in ("orange", "strawberry", "grape", "mango"):
        return np.zeros_like(mask_qua)

    mask_loi = _tao_mask_phan_tich_loi(mask_qua, loai_qua_norm, anh_hsv, anh_lab)
    stats = _tinh_moc_vo_khoe_va_khong_gian_sang(anh_hsv, anh_lab, mask_loi)
    if stats is None:
        return np.zeros_like(mask_qua)

    H = anh_hsv[:, :, 0].astype(np.float32)
    S = anh_hsv[:, :, 1].astype(np.float32)
    V = anh_hsv[:, :, 2].astype(np.float32)
    L = anh_lab[:, :, 0].astype(np.float32)
    A = anh_lab[:, :, 1].astype(np.float32)
    B = anh_lab[:, :, 2].astype(np.float32)

    choi_sang = stats["choi_sang"]
    choi_nhe = stats["choi_nhe"]
    L_norm = stats["L_norm"]
    l_std = stats["l_std"]

    if loai_qua_norm == "orange":
        moc_trang = (mask_loi > 0) & (~choi_sang) & (S < 68) & (L >= 115) & (V < 238)
        moc_xanh = (mask_loi > 0) & (H >= 35) & (H <= 88) & (S >= 28) & (V >= 55)
        mask_moc = (moc_trang | moc_xanh).astype(np.uint8) * 255
    elif loai_qua_norm == "strawberry":
        # Mốc xám/trắng trung tính (Botrytis), tránh ánh bóng loá và vùng vỏ đỏ/hồng
        moc_dau = (
            (mask_loi > 0) & (~choi_nhe) &
            (S < 58) & (L >= 100) & (L <= 228) & (V < 232) &
            (np.abs(A - 128.0) < 16.0) &
            (np.abs(B - 128.0) < 20.0)
        )
        mask_moc = moc_dau.astype(np.uint8) * 255
    elif loai_qua_norm == "grape":
        is_green_grape = (stats["a_med"] < 126.0) and (stats["l_med"] > 75.0)
        s_moc_max = 32 if is_green_grape else 38
        # Lọc thêm l_std >= 7.0 và L_norm > 130 để không bắt nhầm lớp phấn trắng tự nhiên mịn
        moc_nho = (
            (mask_loi > 0) & (~choi_nhe) &
            (S < s_moc_max) &
            (L >= 115) & (L <= 228) & (V < 228) &
            (L_norm > 130) & (l_std >= 7.0) &
            (np.abs(A - 128.0) < 13.0) &
            (np.abs(B - 128.0) < 16.0)
        )
        mask_moc = moc_nho.astype(np.uint8) * 255
    else:
        # Xoài: mốc trắng/xám bông quanh cuống hoặc vết nứt thối
        moc_xoai = (
            (mask_loi > 0) & (~choi_nhe) &
            (S < 42) & (L >= 120) & (L <= 225) & (V < 228) &
            (l_std >= 7.0) &
            (np.abs(A - 128.0) < 13.0) &
            (np.abs(B - 128.0) < 16.0)
        )
        mask_moc = moc_xoai.astype(np.uint8) * 255

    mask_moc = cv2.morphologyEx(
        mask_moc, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )
    mask_moc = cv2.morphologyEx(
        mask_moc, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    return mask_moc


def tao_mask_vung_toi(anh, mask_qua, loai_qua=None):
    """Phát hiện mảng tối/hoại tử đen đặc thù theo từng loại quả."""
    anh_hsv = cv2.cvtColor(anh, cv2.COLOR_BGR2HSV)
    anh_lab = cv2.cvtColor(anh, cv2.COLOR_BGR2LAB)

    loai_qua_norm = _chuan_hoa_loai_qua(loai_qua, anh_hsv, anh_lab, mask_qua)
    mask_loi = _tao_mask_phan_tich_loi(mask_qua, loai_qua_norm, anh_hsv, anh_lab)
    stats = _tinh_moc_vo_khoe_va_khong_gian_sang(anh_hsv, anh_lab, mask_loi)
    if stats is None:
        return np.zeros_like(mask_qua)

    kenh_v = anh_hsv[:, :, 2].astype(np.float32)
    kenh_l = anh_lab[:, :, 0].astype(np.float32)
    kenh_a = anh_lab[:, :, 1].astype(np.float32)

    v_ref, l_ref, a_ref = stats["v_ref"], stats["l_ref"], stats["a_ref"]
    L_norm = stats["L_norm"]
    blackhat = stats["blackhat"]
    blackhat_smooth = stats["blackhat_smooth"]

    open_size = 3
    close_size = 9

    if loai_qua_norm == "grape":
        is_green_grape = (stats["a_med"] < 126.0) and (stats["l_med"] > 75.0)
        if is_green_grape:
            mask_vung_toi = (
                (mask_loi > 0) & (kenh_v >= 22) &
                (L_norm < 102) & (kenh_v < v_ref * 0.66) & (kenh_l < l_ref * 0.72)
            )
        else:
            # Nho tím/đen: đòi hỏi đồng thời sụt sáng cục bộ và đáp ứng Black-Hat mạnh
            mask_vung_toi = (
                (mask_loi > 0) & (kenh_v >= 24) &
                (L_norm < 94) & (blackhat_smooth > 24) &
                (kenh_v < v_ref * 0.65) & (kenh_l < l_ref * 0.72)
            )
        close_size = 5
        open_size = 5
    elif loai_qua_norm == "strawberry":
        mask_vung_toi = (
            (mask_loi > 0) &
            (
                ((L_norm < 98) & (kenh_v < v_ref * 0.65) & (kenh_l < l_ref * 0.70)) |
                ((kenh_v < 60) & (L_norm < 110) & (kenh_a < a_ref - 15.0))
            )
        )
        close_size = 7
        open_size = 5
    elif loai_qua_norm == "mango":
        # Đốm đen thán thư và mảng hoại tử trên xoài
        mask_vung_toi = (
            (mask_loi > 0) &
            (
                (((L_norm < 104) | (blackhat_smooth > 21)) & (kenh_v < v_ref * 0.72) & (kenh_l < l_ref * 0.80)) |
                ((kenh_v < 68) & (L_norm < 116))
            )
        )
        close_size = 7
        open_size = 5
    else:
        toi_cuc_bo = (
            ((L_norm < 104) | (blackhat > 24)) &
            (kenh_v < v_ref * 0.80) &
            (kenh_l < l_ref * 0.85)
        )
        hoai_tu_den = (kenh_v < 72) & (L_norm < 115)
        mask_vung_toi = (mask_loi > 0) & (toi_cuc_bo | hoai_tu_den)
        close_size = 5 if loai_qua_norm == "banana" else 9

    mask_vung_toi = mask_vung_toi.astype(np.uint8) * 255
    mask_vung_toi = cv2.morphologyEx(
        mask_vung_toi, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    )
    mask_vung_toi = cv2.morphologyEx(
        mask_vung_toi, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size))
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


def _phan_tich_be_mat_mot_qua(anh_xu_ly, mask_i, fruit_key=None):
    """Đo định lượng bề mặt OpenCV cho 1 đối tượng quả cụ thể."""
    h, w = anh_xu_ly.shape[:2]
    x, y, bw, bh = cv2.boundingRect(mask_i)
    pad = 12
    rx1, ry1 = max(0, x - pad), max(0, y - pad)
    rx2, ry2 = min(w, x + bw + pad), min(h, y + bh + pad)

    anh_roi = anh_xu_ly[ry1:ry2, rx1:rx2]
    mask_roi = mask_i[ry1:ry2, rx1:rx2]

    fruit_key_norm = _normalize_fruit_key(fruit_key)
    min_area_map = {"strawberry": 0.40, "mango": 0.25, "grape": 0.25}
    min_pct = min_area_map.get(fruit_key_norm, 0.15)

    mask_mau = tao_mask_mau(anh_roi, mask_roi, loai_qua=fruit_key_norm)
    mask_vung_toi = tao_mask_vung_toi(anh_roi, mask_roi, loai_qua=fruit_key_norm)
    mask_moc = tao_mask_moc(anh_roi, mask_roi, loai_qua=fruit_key_norm)

    defect_raw = cv2.bitwise_or(cv2.bitwise_or(mask_mau, mask_vung_toi), mask_moc)
    cinfo = phan_tich_contour_vung_hong(defect_raw, mask_roi, min_area_pct=min_pct)
    defect_clean = cinfo["clean_mask"]

    offset = np.array([[[rx1, ry1]]], dtype=np.int32)
    shifted_contours = [cnt + offset for cnt in cinfo["contours"]]

    brown_r = tinh_ty_le_mask(cv2.bitwise_and(mask_mau, defect_clean), mask_roi)
    dark_r = tinh_ty_le_mask(cv2.bitwise_and(mask_vung_toi, defect_clean), mask_roi)
    mold_r = tinh_ty_le_mask(cv2.bitwise_and(mask_moc, defect_clean), mask_roi)
    total_r = cinfo["total_defect_ratio"]
    max_r = cinfo["max_defect_ratio"]
    n_def = cinfo["num_defects"]

    penalty = (total_r * 1.4) + (max_r * 2.2) + (mold_r * 2.5)
    surface_score = int(np.clip(round(100 - penalty), 5, 100))

    if surface_score >= 75:
        status_cv = "Tươi"
    elif surface_score >= 50:
        status_cv = "Cần kiểm tra"
    else:
        status_cv = "Kém tươi"

    return {
        "bbox": (x, y, bw, bh),
        "roi_box": (rx1, ry1, rx2, ry2),
        "defect_clean": defect_clean,
        "shifted_contours": shifted_contours,
        "brown_ratio": brown_r,
        "dark_ratio": dark_r,
        "mold_ratio": mold_r,
        "total_defect_ratio": total_r,
        "max_defect_ratio": max_r,
        "num_defects": n_def,
        "surface_score": surface_score,
        "status_cv": status_cv,
    }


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

    min_area_map = {"strawberry": 0.40, "mango": 0.25, "grape": 0.25}
    min_pct = min_area_map.get(_normalize_fruit_key(loai_qua), 0.15)

    defect_raw = cv2.bitwise_or(cv2.bitwise_or(mask_mau, mask_vung_toi), mask_moc)
    contour_info = phan_tich_contour_vung_hong(defect_raw, mask_qua, min_area_pct=min_pct)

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
    multi_fruit="auto",
    allow_empty: bool = False,
):
    """
    Phân tích định lượng bề mặt thuần OpenCV (giữ tương thích ngược cho script kiểm thử độc lập).
    """
    if max_size is None:
        max_size = 360 if multi_fruit is False else 440

    img_rgb = np.array(rgb_image)
    img_bgr_raw = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    anh_xu_ly = tien_xu_ly_anh(img_bgr_raw, kich_thuoc=max_size)
    h, w = anh_xu_ly.shape[:2]
    danh_sach_mask = phan_doan_nhieu_qua(
        anh_xu_ly,
        multi_fruit=multi_fruit,
        allow_empty=allow_empty,
    )

    if not danh_sach_mask:
        return {
            "brown_ratio": 0.0,
            "dark_ratio": 0.0,
            "mold_ratio": 0.0,
            "total_defect_ratio": 0.0,
            "max_defect_ratio": 0.0,
            "num_defects": 0,
            "surface_score": 0,
            "mean_sat": 0.0,
            "std_hue": 0.0,
            "fruit_count": 0,
            "per_fruit": [],
            "visual_analysis": _tao_anh_canh_bao_khong_qua(rgb_image),
        }

    mask_tong = np.zeros((h, w), dtype=np.uint8)
    defect_tong = np.zeros((h, w), dtype=np.uint8)
    per_fruit = []
    all_defect_contours = []

    for idx, mask_i in enumerate(danh_sach_mask, start=1):
        mask_tong = cv2.bitwise_or(mask_tong, mask_i)
        surf = _phan_tich_be_mat_mot_qua(anh_xu_ly, mask_i, fruit_key=fruit_hint)
        rx1, ry1, rx2, ry2 = surf["roi_box"]
        defect_tong[ry1:ry2, rx1:rx2] = cv2.bitwise_or(
            defect_tong[ry1:ry2, rx1:rx2], surf["defect_clean"]
        )
        all_defect_contours.extend(surf["shifted_contours"])

        per_fruit.append({
            "fruit_id": idx,
            "bbox": surf["bbox"],
            "surface_score": surf["surface_score"],
            "status_cv": surf["status_cv"],
            "brown_ratio": surf["brown_ratio"],
            "dark_ratio": surf["dark_ratio"],
            "mold_ratio": surf["mold_ratio"],
            "total_defect_ratio": surf["total_defect_ratio"],
            "max_defect_ratio": surf["max_defect_ratio"],
            "num_defects": surf["num_defects"],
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



def _tao_danh_gia_rieng_mot_qua(
    fruit_key,
    status: str,
    surface_score: int,
    brown_ratio: float,
    mean_sat: float,
    yolo_cnn_conflict: bool = False,
    conflict_note: str = "",
):
    """Sinh nhận xét màu sắc, bề mặt, bảo quản, khuyến nghị và chế biến riêng cho từng quả."""
    if mean_sat >= 110 and brown_ratio < 10:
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

    meta = FRUIT_ADVICE_MAP.get(fruit_key)
    if status == "Tươi":
        preservation = meta["fresh_preserve"] if meta else "5 - 7 ngày (Ngăn mát 2°C – 4°C)"
        advice = meta["fresh_advice"] if meta else "Hoa quả đạt độ tươi chuẩn, vỏ căng và tỷ lệ vùng sẫm màu thấp."
        culinary = meta["fresh_culinary"] if meta else "Thưởng thức tươi trực tiếp, làm salad hoặc ép lạnh."
    elif status == "Cần kiểm tra":
        preservation = meta["warn_preserve"] if meta else "1 - 3 ngày (Ưu tiên dùng sớm)"
        advice = (
            meta["warn_advice"]
            if meta
            else f"Phát hiện {brown_ratio}% diện tích vỏ sẫm màu. Nên kiểm tra bằng tay và ưu tiên dùng sớm."
        )
        culinary = meta["warn_culinary"] if meta else "Thích hợp xay sinh tố, làm sữa chua dầm hoặc nướng bánh."
    else:
        preservation = meta["rotten_preserve"] if meta else "Dùng ngay / Loại bỏ phần hỏng"
        advice = (
            meta["rotten_advice"]
            if meta
            else "Phát hiện dấu hiệu hư hỏng hoặc thâm nhũn rõ rệt. Cần loại bỏ phần hỏng trước khi sử dụng."
        )
        culinary = meta["rotten_culinary"] if meta else "Không khuyến nghị chế biến nếu đã hỏng nặng hoặc có mùi lạ."

    if yolo_cnn_conflict:
        if conflict_note:
            advice += f" ({conflict_note})"
        else:
            advice += " (Lưu ý: Có độ lệch nhận diện giữa YOLO và CNN, nên kiểm tra trực quan thêm.)"

    return {
        "color": color_eval,
        "surface": surface_eval,
        "preservation": preservation,
        "advice": advice,
        "culinary": culinary,
    }


# =========================================================
# PHẦN 4: PHÂN TÍCH TỔNG HỢP HYBRID AI 3 TẦNG (YOLO + CNN + OPENCV)
# =========================================================
def analyze_fruit_image(
    image: Image.Image,
    model,
    preprocess,
    device,
    fruit_type: str = "Tự động nhận diện",
    strict: bool = False,
    multi_fruit="auto",
):
    """
    Pipeline Hybrid AI 3 tầng:
    0) Lọc nhanh ảnh rỗng / đơn sắc / quá tối -> báo 'Không nhận dc ảnh'.
    1) Định vị từng quả (YOLO-First + Local GrabCut -> tự động lùi về GrabCut toàn khung nếu cần).
    2) Suy luận EfficientNetV2B0 theo lô (Batch TTA) cho TỪNG QUẢ riêng biệt,
       tích hợp cổng lọc NonFruit / OOD và đối chiếu chéo YOLO – CNN (Cross-Check).
    3) Phân tích bề mặt OpenCV chuyên biệt theo đúng loại quả của từng đối tượng,
       hợp nhất 70% Deep Learning + 30% OpenCV Surface Score và trực quan hóa bản đồ tổng hợp.
    """
    if image is None:
        return _tao_ket_qua_khong_nhan_duoc_anh(None, "Không có dữ liệu ảnh đầu vào.")

    rgb_image = image.convert("RGB")

    # 0. Kiểm tra ảnh rỗng / toàn trắng / toàn đen / quá nhỏ
    is_empty, empty_reason = _kiem_tra_anh_rong(rgb_image)
    if is_empty:
        return _tao_ket_qua_khong_nhan_duoc_anh(rgb_image, empty_reason)

    # Giải nén bundle (hỗ trợ cả Dual-YOLO mới, dict cũ chỉ có khóa "yolo", hoặc tf.keras.Model thuần)
    if isinstance(model, dict):
        cnn_model = model["cnn"]
        yolo_custom = model.get("yolo_custom")
        yolo_custom_name = model.get("yolo_custom_name", "")
        yolo_custom_status = model.get("yolo_custom_status", "disabled")
        yolo_coco = model.get("yolo_coco")
        yolo_coco_name = model.get("yolo_coco_name", "")
        yolo_coco_status = model.get("yolo_coco_status", "disabled")
        yolo_status = model.get(
            "yolo_status",
            "ok" if (yolo_custom is not None or yolo_coco is not None) else "disabled",
        )
        # Tương thích ngược nếu caller truyền dict kiểu cũ chỉ có khóa "yolo"
        if yolo_custom is None and yolo_coco is None and model.get("yolo") is not None:
            if model.get("yolo_is_custom", False):
                yolo_custom = model["yolo"]
                yolo_custom_name = model.get("yolo_name", "custom.pt")
                yolo_custom_status = "ok"
            else:
                yolo_coco = model["yolo"]
                yolo_coco_name = model.get("yolo_name", "yolov8n.pt")
                yolo_coco_status = "ok"
    else:
        cnn_model = model
        yolo_custom = None
        yolo_custom_name = ""
        yolo_custom_status = "disabled"
        yolo_coco = None
        yolo_coco_name = ""
        yolo_coco_status = "disabled"
        yolo_status = "disabled"

    class_names = preprocess if isinstance(preprocess, (list, tuple)) else DEFAULT_CLASS_NAMES
    manual_key = _normalize_fruit_key(fruit_type) if fruit_type != "Tự động nhận diện" else None

    orig_w, orig_h = rgb_image.size
    img_bgr_raw = cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2BGR)
    work_size = 380 if multi_fruit is False else 460
    anh_xu_ly = tien_xu_ly_anh(img_bgr_raw, kich_thuoc=work_size)
    h, w = anh_xu_ly.shape[:2]

    # ---------------------------------------------------------
    # TẦNG 1: ĐỊNH VỊ ĐỐI TƯỢNG (YOLO-FIRST -> FALLBACK GRABCUT)
    # ---------------------------------------------------------
    candidates = []
    strong_non_fruit = False
    used_yolo = False
    used_custom_count = 0
    used_coco_count = 0

    custom_boxes, non_fruit_custom = [], False
    coco_boxes, non_fruit_coco = [], False

    if yolo_custom is not None:
        custom_boxes, non_fruit_custom = _detect_candidates_yolo(
            anh_xu_ly,
            yolo_custom,
            yolo_is_custom=True,
            conf=0.28,
            multi_fruit="auto",
            source_tag="custom",
        )

    if yolo_coco is not None:
        coco_boxes, non_fruit_coco = _detect_candidates_yolo(
            anh_xu_ly,
            yolo_coco,
            yolo_is_custom=False,
            conf=0.25,
            multi_fruit="auto",
            allowed_fruits=DUAL_YOLO_COCO_ALLOWED,
            source_tag="coco",
        )

    if custom_boxes or coco_boxes:
        merged_boxes = _merge_dual_yolo_boxes(
            custom_boxes, coco_boxes, frame_h=h, multi_fruit=multi_fruit
        )
        if merged_boxes:
            used_yolo = True
            for yb in merged_boxes:
                src_tag = yb.get("yolo_source", "custom")
                if src_tag == "custom":
                    used_custom_count += 1
                else:
                    used_coco_count += 1
                mask_i = _segment_fruit_inside_box(anh_xu_ly, yb["bbox"])
                candidates.append({
                    "mask": mask_i,
                    "bbox_xyxy": yb["bbox"],
                    "yolo_label": yb["yolo_label"],
                    "yolo_fruit": yb["yolo_fruit"],
                    "yolo_conf": yb["yolo_conf"],
                    "yolo_source": src_tag,
                })

    strong_non_fruit = non_fruit_custom or (not custom_boxes and non_fruit_coco)

    if not candidates:
        fallback_masks = phan_doan_nhieu_qua(
            anh_xu_ly,
            multi_fruit=multi_fruit,
            allow_empty=True,
        )
        for mask_i in fallback_masks:
            x, y, bw, bh = cv2.boundingRect(mask_i)
            candidates.append({
                "mask": mask_i,
                "bbox_xyxy": (x, y, x + bw, y + bh),
                "yolo_label": None,
                "yolo_fruit": None,
                "yolo_conf": None,
                "yolo_source": None,
            })

    # Nếu cả YOLO và GrabCut đều không tách được đối tượng:
    # Kiểm tra CNN toàn khung để cứu ảnh chụp cận cảnh (macro) khi AI rất chắc chắn (>= 85%)
    if not candidates:
        full_probs = _predict_batch_tta(cnn_model, [rgb_image])[0]
        full_info = _interpret_probs(full_probs, class_names, manual_key=manual_key)
        if (
            (not full_info["is_valid_fruit"])
            or strong_non_fruit
            or full_info["raw_max_prob_pct"] < 85.0
        ):
            return _tao_ket_qua_khong_nhan_duoc_anh(
                rgb_image,
                reason=full_info.get("reason") or "Không phát hiện được đối tượng quả nào trong ảnh.",
                raw_label=full_info.get("raw_label", ""),
                top3=full_info.get("top3", []),
                confidence=int(round(full_info.get("raw_max_prob_pct", 0.0))),
                yolo_status=yolo_status,
                yolo_custom_status=yolo_custom_status,
                yolo_coco_status=yolo_coco_status,
            )
        candidates.append({
            "mask": np.ones((h, w), dtype=np.uint8) * 255,
            "bbox_xyxy": (0, 0, w, h),
            "yolo_label": None,
            "yolo_fruit": None,
            "yolo_conf": None,
            "yolo_source": None,
        })

    # ---------------------------------------------------------
    # TẦNG 2: CROP TỪ ẢNH GỐC ĐỘ PHÂN GIẢI CAO & CHẠY BATCH CNN
    # ---------------------------------------------------------
    sx, sy = orig_w / float(w), orig_h / float(h)
    pil_crops = []
    for cand in candidates:
        x1, y1, x2, y2 = cand["bbox_xyxy"]
        bw, bh = x2 - x1, y2 - y1
        px, py = int(bw * 0.06), int(bh * 0.06)
        ox1 = max(0, int((x1 - px) * sx))
        oy1 = max(0, int((y1 - py) * sy))
        ox2 = min(orig_w, int((x2 + px) * sx))
        oy2 = min(orig_h, int((y2 + py) * sy))
        pil_crops.append(rgb_image.crop((ox1, oy1, max(ox1 + 1, ox2), max(oy1 + 1, oy2))))

    batch_probs = _predict_batch_tta(cnn_model, pil_crops)

    # ---------------------------------------------------------
    # TẦNG 3: PHÂN TÍCH OPENCV TỪNG QUẢ + CROSS-CHECK + HỢP NHẤT
    # ---------------------------------------------------------
    conf_threshold = 85 if strict else 65
    brown_limit = 14.0 if strict else 22.0
    mold_limit = 3.0 if strict else 6.0

    img_hsv = cv2.cvtColor(anh_xu_ly, cv2.COLOR_BGR2HSV)
    mask_tong = np.zeros((h, w), dtype=np.uint8)
    defect_tong = np.zeros((h, w), dtype=np.uint8)
    all_defect_contours = []
    valid_fruits = []
    valid_masks = []
    rejected_infos = []

    for cand, probs in zip(candidates, batch_probs):
        ai = _interpret_probs(probs, class_names, manual_key=manual_key)
        if not ai["is_valid_fruit"]:
            rejected_infos.append(ai)
            continue

        cnn_fruit_key = ai["fruit_key"]
        fruit_key = cnn_fruit_key
        mask_i = cand["mask"]
        yolo_fruit = cand["yolo_fruit"]
        yolo_conf = cand["yolo_conf"] or 0.0
        yolo_source = cand.get("yolo_source")
        is_cand_custom = (yolo_source == "custom")

        ai_fresh_score = ai["ai_fresh_score"]
        rotten_prob = ai["rotten_prob"]
        display_raw_label = ai["raw_label"]
        conflict_note = ""

        # Đối chiếu chéo YOLO – CNN:
        # - YOLO Custom: không bỏ qua mâu thuẫn chỉ vì CNN >= 90% (tránh lỗi xoài xanh -> táo 93%)
        # - YOLO COCO: giữ điều kiện bảo thủ (CNN < 90% và YOLO >= 55%)
        if (
            manual_key is None
            and yolo_fruit is not None
            and cnn_fruit_key is not None
            and yolo_fruit != cnn_fruit_key
        ):
            if is_cand_custom:
                yolo_cnn_conflict = yolo_conf >= 45.0
            else:
                yolo_cnn_conflict = (ai["confidence"] < 90 and yolo_conf >= 55.0)
        else:
            yolo_cnn_conflict = False

        if yolo_cnn_conflict:
            yolo_disp = FRUIT_DISPLAY_MAP.get(yolo_fruit, cand["yolo_label"])
            cnn_disp = FRUIT_DISPLAY_MAP.get(cnn_fruit_key, ai["raw_label"])
            cnn_conf = float(ai["confidence"])
            if (
                is_cand_custom
                and TRUST_CUSTOM_YOLO_SPECIES
                and yolo_conf >= TRUST_CUSTOM_YOLO_MIN_CONF
                and (cnn_conf < TRUST_CUSTOM_YOLO_CNN_MAX_CONF or yolo_conf > cnn_conf)
            ):
                fruit_key = yolo_fruit
                display_raw_label = f"{cand['yolo_label']} (CNN: {ai['raw_label']})"
                conflict_note = (
                    f"YOLO Custom nhận là {yolo_disp} ({yolo_conf}%) nhưng CNN đoán "
                    f"{cnn_disp} ({ai['confidence']}%) — ưu tiên nhãn YOLO Custom và đặt trạng thái Cần kiểm tra."
                )
                idx_yf = next(
                    (i for i, c in enumerate(class_names)
                     if c.lower().startswith("fresh") and _normalize_fruit_key(c) == yolo_fruit),
                    None,
                )
                idx_yr = next(
                    (i for i, c in enumerate(class_names)
                     if c.lower().startswith("rotten") and _normalize_fruit_key(c) == yolo_fruit),
                    None,
                )
                if idx_yf is not None and idx_yr is not None:
                    pf_y, pr_y = float(probs[idx_yf]), float(probs[idx_yr])
                    if (pf_y + pr_y) >= 0.15:
                        ai_fresh_score = (pf_y / (pf_y + pr_y + 1e-8)) * 100.0
                        rotten_prob = (pr_y / (pf_y + pr_y + 1e-8)) * 100.0
                    else:
                        f_tot = sum(float(probs[i]) for i, c in enumerate(class_names) if c.lower().startswith("fresh"))
                        r_tot = sum(float(probs[i]) for i, c in enumerate(class_names) if c.lower().startswith("rotten"))
                        tot_fr = f_tot + r_tot + 1e-8
                        ai_fresh_score = (f_tot / tot_fr) * 100.0
                        rotten_prob = (r_tot / tot_fr) * 100.0
            else:
                if is_cand_custom and TRUST_CUSTOM_YOLO_SPECIES and yolo_conf >= TRUST_CUSTOM_YOLO_MIN_CONF:
                    conflict_note = (
                        f"YOLO Custom nhận là {yolo_disp} ({yolo_conf}%) nhưng CNN đoán "
                        f"{cnn_disp} ({ai['confidence']}%) — giữ nhãn CNN và đặt trạng thái Cần kiểm tra."
                    )
                else:
                    conflict_note = (
                        f"Lưu ý: YOLO ({'Custom' if is_cand_custom else 'COCO'}) nhận là {yolo_disp} ({yolo_conf}%) "
                        f"khác với CNN đoán {cnn_disp} ({ai['confidence']}%), nên kiểm tra trực quan thêm."
                    )

        # Phân tích OpenCV cục bộ theo đúng loại quả (sau đối chiếu YOLO – CNN)
        surf = _phan_tich_be_mat_mot_qua(anh_xu_ly, mask_i, fruit_key=fruit_key)
        rx1, ry1, rx2, ry2 = surf["roi_box"]

        surface_score = surf["surface_score"]
        brown_r = surf["brown_ratio"]
        dark_r = surf["dark_ratio"]
        mold_r = surf["mold_ratio"]
        total_r = surf["total_defect_ratio"]
        max_r = surf["max_defect_ratio"]
        n_def = surf["num_defects"]

        conflict_penalty = 12 if yolo_cnn_conflict else 0
        freshness_idx = int(np.clip(
            round(0.70 * ai_fresh_score + 0.30 * surface_score - conflict_penalty),
            1,
            100,
        ))

        if (
            not yolo_cnn_conflict
            and ai["is_fresh_pred"]
            and ai["confidence"] >= conf_threshold
            and brown_r < brown_limit
            and mold_r < mold_limit
        ):
            st_i, is_fresh_i = "Tươi", True
        elif yolo_cnn_conflict or ai["is_fresh_pred"] or (freshness_idx >= 48 and rotten_prob < 75):
            st_i, is_fresh_i = "Cần kiểm tra", False
        else:
            st_i, is_fresh_i = "Kém tươi", False

        mask_tong = cv2.bitwise_or(mask_tong, mask_i)
        defect_tong[ry1:ry2, rx1:rx2] = cv2.bitwise_or(
            defect_tong[ry1:ry2, rx1:rx2], surf["defect_clean"]
        )
        all_defect_contours.extend(surf["shifted_contours"])

        hue_i = img_hsv[:, :, 0][mask_i > 0]
        sat_i = img_hsv[:, :, 1][mask_i > 0]
        mean_sat_i = round(float(np.mean(sat_i)), 1) if len(sat_i) > 0 else 0.0
        std_hue_i = round(float(np.std(hue_i)), 1) if len(hue_i) > 0 else 15.0

        desc_i = _tao_danh_gia_rieng_mot_qua(
            fruit_key=fruit_key,
            status=st_i,
            surface_score=surface_score,
            brown_ratio=brown_r,
            mean_sat=mean_sat_i,
            yolo_cnn_conflict=yolo_cnn_conflict,
            conflict_note=conflict_note,
        )

        valid_masks.append(mask_i)
        valid_fruits.append({
            "fruit_id": len(valid_fruits) + 1,
            "fruit_key": fruit_key,
            "fruit_name": FRUIT_DISPLAY_MAP.get(
                fruit_key,
                fruit_type if fruit_type != "Tự động nhận diện" else f"❓ {display_raw_label}",
            ),
            "raw_label": display_raw_label,
            "top3": ai["top3"],
            "bbox": surf["bbox"],
            "bbox_xyxy": cand["bbox_xyxy"],
            "status": st_i,
            "status_cv": surf["status_cv"],
            "is_fresh": is_fresh_i,
            "confidence": ai["confidence"],
            "freshness_index": freshness_idx,
            "surface_score": surface_score,
            "color": desc_i["color"],
            "surface": desc_i["surface"],
            "mean_sat": mean_sat_i,
            "std_hue": std_hue_i,
            "brown_ratio": brown_r,
            "dark_ratio": dark_r,
            "mold_ratio": mold_r,
            "total_defect_ratio": total_r,
            "max_defect_ratio": max_r,
            "num_defects": n_def,
            "preservation": desc_i["preservation"],
            "advice": desc_i["advice"],
            "culinary": desc_i["culinary"],
            "yolo_label": cand["yolo_label"],
            "yolo_conf": cand["yolo_conf"],
            "yolo_source": yolo_source,
            "yolo_cnn_conflict": yolo_cnn_conflict,
        })

    if not valid_fruits:
        best_rej = max(
            rejected_infos,
            key=lambda d: d.get("raw_max_prob_pct", 0.0),
            default={},
        )
        return _tao_ket_qua_khong_nhan_duoc_anh(
            rgb_image,
            reason=best_rej.get("reason") or "Không tìm thấy hoa quả hợp lệ trong ảnh.",
            raw_label=best_rej.get("raw_label", ""),
            top3=best_rej.get("top3", []),
            confidence=int(round(best_rej.get("raw_max_prob_pct", 0.0))),
            yolo_status=yolo_status,
            yolo_custom_status=yolo_custom_status,
            yolo_coco_status=yolo_coco_status,
        )

    # Lọc thêm ảnh trắng đen/tài liệu có độ bão hòa rất thấp nhưng softmax lỡ tự tin vừa phải
    hue_vals = img_hsv[:, :, 0][mask_tong > 0]
    sat_vals = img_hsv[:, :, 1][mask_tong > 0]
    mean_sat = float(np.mean(sat_vals)) if len(sat_vals) > 0 else 0.0
    std_hue = float(np.std(hue_vals)) if len(hue_vals) > 0 else 15.0
    max_conf_all = max(f["confidence"] for f in valid_fruits)

    if mean_sat < 22.0 and max_conf_all < 70:
        return _tao_ket_qua_khong_nhan_duoc_anh(
            rgb_image,
            reason="Ảnh thiếu sắc tố đặc trưng của hoa quả (có thể là tài liệu hoặc ảnh xám).",
            raw_label=valid_fruits[0]["raw_label"],
            top3=valid_fruits[0]["top3"],
            confidence=max_conf_all,
            yolo_status=yolo_status,
            yolo_custom_status=yolo_custom_status,
            yolo_coco_status=yolo_coco_status,
        )

    # Tổng hợp theo nguyên tắc an toàn thực phẩm: ưu tiên cảnh báo theo quả xấu nhất
    status_rank = {"Kém tươi": 0, "Cần kiểm tra": 1, "Tươi": 2}
    worst = min(valid_fruits, key=lambda f: (status_rank[f["status"]], f["freshness_index"]))

    unique_names = list(dict.fromkeys(f["fruit_name"] for f in valid_fruits))
    detected_fruit = unique_names[0] if len(unique_names) == 1 else " · ".join(unique_names)
    total_defects_all = sum(f["num_defects"] for f in valid_fruits)

    # ---------------------------------------------------------
    # TRỰC QUAN HÓA KẾT HỢP (TÁCH NỀN + VẾT THÂM + VIỀN + NHÃN)
    # ---------------------------------------------------------
    img_vis_rgb = cv2.cvtColor(anh_xu_ly, cv2.COLOR_BGR2RGB)
    segmented_vis = cv2.bitwise_and(img_vis_rgb, img_vis_rgb, mask=mask_tong)
    faded_bg = (img_vis_rgb * 0.25).astype(np.uint8)
    bg_part = cv2.bitwise_and(faded_bg, faded_bg, mask=cv2.bitwise_not(mask_tong))
    base_vis = cv2.add(segmented_vis, bg_part)

    overlay = base_vis.copy()
    overlay[defect_tong > 0] = [235, 35, 35]
    visual_analysis = cv2.addWeighted(base_vis, 0.58, overlay, 0.42, 0)

    cv2.drawContours(visual_analysis, all_defect_contours, -1, (255, 215, 0), 1)

    if len(valid_fruits) == 1:
        info = valid_fruits[0]
        if info["status"] == "Tươi":
            border_color = (46, 204, 113)
        elif info["status"] == "Cần kiểm tra":
            border_color = (243, 156, 18)
        else:
            border_color = (231, 76, 60)

        cnts_one, _ = cv2.findContours(valid_masks[0], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(visual_analysis, cnts_one, -1, border_color, 2)

        x1, y1, x2, y2 = info["bbox_xyxy"]
        if used_yolo:
            cv2.rectangle(visual_analysis, (x1, y1), (x2, y2), border_color, 1)

        label = f"Q{info['fruit_id']}: {info['freshness_index']}"
        if info["yolo_cnn_conflict"]:
            label += " (!)"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        lx = max(2, min(w - tw - 6, x1 + 2))
        ly = max(th + 6, y1 + th + 4)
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

        # Đánh số #1..#5 tại tâm 5 vết thâm lớn nhất
        sorted_all_defects = sorted(all_defect_contours, key=cv2.contourArea, reverse=True)
        for idx, cnt in enumerate(sorted_all_defects[:5], start=1):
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
        for mask_i, info in zip(valid_masks, valid_fruits):
            if info["status"] == "Tươi":
                border_color = (46, 204, 113)
            elif info["status"] == "Cần kiểm tra":
                border_color = (243, 156, 18)
            else:
                border_color = (231, 76, 60)

            cnts_i, _ = cv2.findContours(mask_i, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(visual_analysis, cnts_i, -1, border_color, 2)

            x1, y1, x2, y2 = info["bbox_xyxy"]
            if used_yolo:
                cv2.rectangle(visual_analysis, (x1, y1), (x2, y2), border_color, 1)

            label = f"Q{info['fruit_id']}: {info['freshness_index']}"
            if info["yolo_cnn_conflict"]:
                label += " (!)"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            lx = max(2, min(w - tw - 6, x1 + 2))
            ly = max(th + 6, y1 + th + 4)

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

    # Lấy thông tin mô tả của quả xấu nhất (ưu tiên cảnh báo an toàn thực phẩm)
    color_eval = worst["color"]
    surface_eval = worst["surface"]
    preservation = worst["preservation"]
    advice = worst["advice"]
    culinary = worst["culinary"]

    n_fresh = sum(1 for f in valid_fruits if f["status"] == "Tươi")
    n_warn = sum(1 for f in valid_fruits if f["status"] == "Cần kiểm tra")
    n_bad = sum(1 for f in valid_fruits if f["status"] == "Kém tươi")
    avg_freshness = round(float(np.mean([f["freshness_index"] for f in valid_fruits])), 1)
    lot_summary = {
        "total": len(valid_fruits),
        "fresh": n_fresh,
        "warn": n_warn,
        "bad": n_bad,
        "avg_freshness": avg_freshness,
    }

    if len(valid_fruits) > 1:
        advice = (
            f"[Phát hiện {len(valid_fruits)} quả: {n_fresh} Tươi · "
            f"{n_warn} Cần kiểm tra · {n_bad} Kém tươi] " + advice
        )
        if any(f["yolo_cnn_conflict"] for f in valid_fruits) and not worst["yolo_cnn_conflict"]:
            advice += " (Lưu ý: Có độ lệch nhận diện giữa YOLO và CNN, nên kiểm tra trực quan thêm.)"

    if used_yolo:
        if used_custom_count > 0 and used_coco_count > 0:
            detector_label = (
                f"Dual-YOLO ({yolo_custom_name}: {used_custom_count} · "
                f"{yolo_coco_name}: {used_coco_count})"
            )
        elif used_custom_count > 0:
            extra = f" | dự phòng: {yolo_coco_name}" if yolo_coco is not None else ""
            detector_label = f"YOLOv8 Custom ({yolo_custom_name}){extra}"
        else:
            if yolo_custom is not None:
                extra = f" | Custom: {yolo_custom_name}"
            elif yolo_custom_status not in ("ok", "disabled"):
                extra = f" | Custom lỗi: {yolo_custom_status}"
            else:
                extra = ""
            detector_label = f"YOLOv8 COCO ({yolo_coco_name or 'yolov8n.pt'}){extra} + GrabCut cục bộ"
    else:
        if yolo_status == "missing_ultralytics" or yolo_status.startswith("missing_ultralytics ("):
            detail_err = yolo_status[len("missing_ultralytics"):].strip()
            detector_label = f"GrabCut (chưa cài ultralytics{(' ' + detail_err) if detail_err else ''})"
        elif yolo_custom is None and yolo_coco is None and yolo_status not in ("ok", "disabled"):
            detector_label = f"GrabCut (lỗi nạp Dual-YOLO: {yolo_status})"
        elif yolo_custom is not None or yolo_coco is not None:
            detector_label = "GrabCut (Dual-YOLO không bắt được khung quả)"
        else:
            detector_label = "GrabCut toàn khung"

    advice += f" [Bộ dò: {detector_label}]"

    return {
        "raw_label": worst["raw_label"],
        "top3": worst["top3"],
        "fruit": detected_fruit,
        "status": worst["status"],
        "is_fresh": worst["is_fresh"],
        "confidence": worst["confidence"],
        "freshness_index": worst["freshness_index"],
        "surface_score": worst["surface_score"],
        "color": color_eval,
        "surface": surface_eval,
        "brown_ratio": worst["brown_ratio"],
        "dark_ratio": worst["dark_ratio"],
        "mold_ratio": worst["mold_ratio"],
        "total_defect_ratio": worst["total_defect_ratio"],
        "max_defect_ratio": worst["max_defect_ratio"],
        "num_defects": total_defects_all,
        "fruit_count": len(valid_fruits),
        "per_fruit": valid_fruits,
        "lot_summary": lot_summary,
        "mean_sat": worst["mean_sat"],
        "std_hue": worst["std_hue"],
        "preservation": preservation,
        "advice": advice,
        "culinary": culinary,
        "detector": detector_label,
        "used_yolo": used_yolo,
        "yolo_status": yolo_status,
        "yolo_custom_status": yolo_custom_status,
        "yolo_coco_status": yolo_coco_status,
        "visual_analysis": Image.fromarray(visual_analysis),
    }


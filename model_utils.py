import os
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

# Trỏ trực tiếp tới file model.pth nằm cùng thư mục trên GitHub / Streamlit Cloud
MODEL_PATH = "model.pth"

MODEL_CLASSES = [
    "freshapples",
    "freshbanana",
    "freshoranges",
    "rottenapples",
    "rottenbanana",
    "rottenoranges",
]

FRUIT_DISPLAY_MAP = {
    "apples": "🍎 Táo",
    "banana": "🍌 Chuối",
    "oranges": "🍊 Cam / Quýt",
}


def get_preprocess_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


def load_freshness_model(device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Không tìm thấy file {MODEL_PATH}. Hãy đảm bảo file model.pth nằm cùng thư mục với app.py!"
        )

    try:
        checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    except Exception:
        checkpoint = torch.load(MODEL_PATH, map_location=device)

    if isinstance(checkpoint, dict):
        model = models.mobilenet_v3_large(weights=None)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, len(MODEL_CLASSES))
        model.load_state_dict(checkpoint)
    else:
        model = checkpoint

    model.to(device)
    model.eval()
    preprocess = get_preprocess_transform()
    return model, preprocess, device


# =========================================================
# TÍCH HỢP PIPELINE OPENCV (GRABCUT + PHÂN TÍCH PHỔ MÀU HSV)
# =========================================================
def analyze_opencv_features(rgb_image: Image.Image, max_size: int = 400):
    img_rgb = np.array(rgb_image)
    h, w = img_rgb.shape[:2]
    scale = max_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)

    img_resized = cv2.resize(img_rgb, (new_w, new_h))
    img_blur = cv2.GaussianBlur(img_resized, (5, 5), 0)
    img_bgr = cv2.cvtColor(img_blur, cv2.COLOR_RGB2BGR)

    # 1. Phân đoạn tách nền quả bằng GrabCut
    mask = np.zeros((new_h, new_w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    rect = (int(new_w * 0.1), int(new_h * 0.1), int(new_w * 0.8), int(new_h * 0.8))

    try:
        cv2.grabCut(img_bgr, mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
        mask_qua = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except Exception:
        mask_qua = np.ones((new_h, new_w), dtype=np.uint8) * 255

    if np.count_nonzero(mask_qua) < (new_h * new_w * 0.05):
        mask_qua = np.ones((new_h, new_w), dtype=np.uint8) * 255

    # 2. Tạo mask vùng màu nâu/thâm (HSV) trên quả
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask_mau = cv2.inRange(img_hsv, np.array([10, 40, 20]), np.array([30, 255, 200]))
    mask_mau = cv2.bitwise_and(mask_mau, mask_qua)

    # 3. Tạo mask vùng tối (phân vị 30% kênh V trên quả)
    kenh_v = img_hsv[:, :, 2]
    gia_tri_v = kenh_v[mask_qua > 0]
    if len(gia_tri_v) > 0:
        nguong_v = np.percentile(gia_tri_v, 30)
        mask_vung_toi = np.zeros_like(mask_qua)
        mask_vung_toi[(kenh_v < nguong_v) & (mask_qua > 0)] = 255
        kernel = np.ones((3, 3), np.uint8)
        mask_vung_toi = cv2.morphologyEx(mask_vung_toi, cv2.MORPH_OPEN, kernel)
    else:
        mask_vung_toi = np.zeros_like(mask_qua)

    # 4. Tính tỷ lệ phần trăm trên diện tích quả
    so_pixel_qua = max(np.count_nonzero(mask_qua), 1)
    brown_ratio = round(float(np.count_nonzero(mask_mau) / so_pixel_qua * 100), 1)
    dark_ratio = round(float(np.count_nonzero(mask_vung_toi) / so_pixel_qua * 100), 1)

    # 5. Tạo ảnh trực quan hóa vùng tổn thương/thâm (khoanh đỏ lên ảnh quả đã tách nền)
    segmented_vis = cv2.bitwise_and(img_resized, img_resized, mask=mask_qua)
    defect_mask = cv2.bitwise_or(mask_mau, mask_vung_toi)
    overlay = segmented_vis.copy()
    overlay[defect_mask > 0] = [220, 38, 38]
    visual_analysis = cv2.addWeighted(segmented_vis, 0.65, overlay, 0.35, 0)

    return {
        "brown_ratio": brown_ratio,
        "dark_ratio": dark_ratio,
        "visual_analysis": Image.fromarray(visual_analysis),
        "mask_qua": Image.fromarray(mask_qua),
    }


def analyze_fruit_image(
    image: Image.Image,
    model,
    preprocess,
    device,
    fruit_type: str = "Tự động nhận diện",
    strict: bool = False
):
    rgb_image = image.convert("RGB")

    # Chạy phân tích OpenCV (GrabCut + Màu sắc + Vùng tối)
    cv_stats = analyze_opencv_features(rgb_image)
    brown_ratio = cv_stats["brown_ratio"]
    dark_ratio = cv_stats["dark_ratio"]

    # Chạy dự đoán Deep Learning (MobileNetV3)
    input_tensor = preprocess(rgb_image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = F.softmax(outputs, dim=1)
        conf_tensor, pred_idx = torch.max(probs, 1)

    raw_label = MODEL_CLASSES[pred_idx.item()]
    confidence = int(round(conf_tensor.item() * 100))
    is_fresh_pred = raw_label.startswith("fresh")

    detected_fruit = fruit_type
    if fruit_type == "Tự động nhận diện":
        for key, display_name in FRUIT_DISPLAY_MAP.items():
            if key in raw_label:
                detected_fruit = display_name
                break

    conf_threshold = 85 if strict else 65

    if is_fresh_pred and confidence >= conf_threshold and brown_ratio < 18.0:
        return {
            "raw_label": raw_label,
            "fruit": detected_fruit,
            "status": "Tươi",
            "is_fresh": True,
            "confidence": confidence,
            "color": "Tươi sáng, đồng đều",
            "surface": "Căng mịn, ít khuyết điểm",
            "brown_ratio": brown_ratio,
            "dark_ratio": dark_ratio,
            "visual_analysis": cv_stats["visual_analysis"],
            "preservation": "5 - 7 ngày (Ngăn mát)",
            "advice": "Hoa quả đạt độ tươi tốt, vùng sẫm màu thấp. Hãy bảo quản nơi khô ráo hoặc ngăn mát tủ lạnh.",
            "culinary": "Thưởng thức trực tiếp, làm salad trái cây hoặc ép lạnh giữ trọn vitamin."
        }
    elif is_fresh_pred:
        return {
            "raw_label": raw_label,
            "fruit": detected_fruit,
            "status": "Cần kiểm tra",
            "is_fresh": False,
            "confidence": confidence,
            "color": "Hơi sẫm / Có đốm nâu nhẹ",
            "surface": "Xuất hiện vết thâm nhỏ",
            "brown_ratio": brown_ratio,
            "dark_ratio": dark_ratio,
            "visual_analysis": cv_stats["visual_analysis"],
            "preservation": "2 - 3 ngày",
            "advice": f"Tỷ lệ vùng nâu ({brown_ratio}%) hoặc độ tin cậy ở mức trung bình. Nên cất ngăn mát và ưu tiên dùng sớm.",
            "culinary": "Rất hợp để xay sinh tố, làm sữa chua dầm hoặc nướng bánh."
        }
    else:
        return {
            "raw_label": raw_label,
            "fruit": detected_fruit,
            "status": "Kém tươi",
            "is_fresh": False,
            "confidence": confidence,
            "color": "Sẫm màu / Biến đổi sắc tố",
            "surface": "Có dấu hiệu dập nát hoặc hư hỏng",
            "brown_ratio": brown_ratio,
            "dark_ratio": dark_ratio,
            "visual_analysis": cv_stats["visual_analysis"],
            "preservation": "Dùng ngay / Loại bỏ phần hỏng",
            "advice": "AI phát hiện dấu hiệu hư hỏng rõ rệt trên bề mặt vỏ, hãy kiểm tra kỹ mùi và độ mềm trước khi dùng.",
            "culinary": "Chỉ nên dùng phần thịt quả còn nguyên vẹn để nấu mứt hoặc sốt."
        }

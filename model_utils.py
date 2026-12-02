import os
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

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
# TỐI ƯU HÓA XỬ LÝ ẢNH OPENCV (CHỐNG NHIỄU NỀN & SÁNG BÓNG)
# =========================================================
def analyze_opencv_features(rgb_image: Image.Image, max_size: int = 320):
    img_rgb = np.array(rgb_image)
    h, w = img_rgb.shape[:2]
    scale = max_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)

    img_resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    img_blur = cv2.GaussianBlur(img_resized, (5, 5), 0)
    img_bgr = cv2.cvtColor(img_blur, cv2.COLOR_RGB2BGR)

    # 1. Phân đoạn tách nền thông minh (GrabCut + Khử nền trắng/xám sáng)
    mask = np.zeros((new_h, new_w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    rect = (int(new_w * 0.08), int(new_h * 0.08), int(new_w * 0.84), int(new_h * 0.84))

    try:
        cv2.grabCut(img_bgr, mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
        mask_qua = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except Exception:
        mask_qua = np.ones((new_h, new_w), dtype=np.uint8) * 255

    # Loại bỏ viền nền trắng tinh (thường gặp ở ảnh dataset Kaggle/studio)
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    white_bg = (img_hsv[:, :, 1] < 25) & (img_hsv[:, :, 2] > 235)
    mask_qua[white_bg] = 0

    # Làm sạch vùng tách quả bằng Morphology & giữ lại contour lớn nhất
    kernel_clean = np.ones((5, 5), np.uint8)
    mask_qua = cv2.morphologyEx(mask_qua, cv2.MORPH_CLOSE, kernel_clean)
    mask_qua = cv2.morphologyEx(mask_qua, cv2.MORPH_OPEN, kernel_clean)

    contours, _ = cv2.findContours(mask_qua, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_cnt) > (new_h * new_w * 0.05):
            mask_qua = np.zeros_like(mask_qua)
            cv2.drawContours(mask_qua, [largest_cnt], -1, 255, thickness=cv2.FILLED)
        else:
            mask_qua = np.ones((new_h, new_w), dtype=np.uint8) * 255
    else:
        mask_qua = np.ones((new_h, new_w), dtype=np.uint8) * 255

    # Co nhẹ viền mask 2px để tránh tính nhầm bóng đổ mép quả vào vùng tối/nâu
    mask_qua_eroded = cv2.erode(mask_qua, np.ones((3, 3), np.uint8), iterations=1)
    if np.count_nonzero(mask_qua_eroded) > 100:
        mask_qua = mask_qua_eroded

    so_pixel_qua = max(np.count_nonzero(mask_qua), 1)

    # 2. Nhận diện vùng đốm nâu / thâm / dập (HSV cải tiến: tách biệt vỏ cam/vàng tươi với nâu xỉn)
    # Nâu/thâm đặc trưng bởi Hue [5..28], Saturation [45..255], và Value thấp/trung bình [15..165]
    mask_mau = cv2.inRange(img_hsv, np.array([5, 45, 15]), np.array([28, 255, 165]))
    mask_mau = cv2.bitwise_and(mask_mau, mask_qua)
    mask_mau = cv2.morphologyEx(mask_mau, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # 3. Nhận diện vùng tối bất thường (kết hợp ngưỡng cố định V < 65 và ngưỡng thích ứng)
    kenh_v = img_hsv[:, :, 2]
    gia_tri_v = kenh_v[mask_qua > 0]
    if len(gia_tri_v) > 0:
        adaptive_v = min(np.percentile(gia_tri_v, 22), 95)
        mask_vung_toi = np.zeros_like(mask_qua)
        mask_vung_toi[(kenh_v < adaptive_v) & (mask_qua > 0)] = 255
        mask_vung_toi = cv2.morphologyEx(mask_vung_toi, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    else:
        mask_vung_toi = np.zeros_like(mask_qua)

    # 4. Tính các chỉ số định lượng trên bề mặt quả
    brown_ratio = round(float(np.count_nonzero(mask_mau) / so_pixel_qua * 100), 1)
    dark_ratio = round(float(np.count_nonzero(mask_vung_toi) / so_pixel_qua * 100), 1)

    # Độ đồng đều màu sắc (dựa trên độ lệch chuẩn kênh Hue & Saturation trên quả)
    hue_vals = img_hsv[:, :, 0][mask_qua > 0]
    sat_vals = img_hsv[:, :, 1][mask_qua > 0]
    mean_sat = float(np.mean(sat_vals)) if len(sat_vals) > 0 else 128.0
    std_hue = float(np.std(hue_vals)) if len(hue_vals) > 0 else 15.0

    # Điểm sức khỏe bề mặt tổng hợp (0 - 100)
    penalty = (brown_ratio * 1.6) + (max(0.0, dark_ratio - 12.0) * 0.9)
    surface_score = int(np.clip(round(100 - penalty), 5, 100))

    # 5. Tạo ảnh trực quan hóa: Khung viền xanh bao quả + Phủ đỏ vùng nghi ngờ hư hỏng
    segmented_vis = cv2.bitwise_and(img_resized, img_resized, mask=mask_qua)
    # Làm mờ nhẹ phần nền bị loại bỏ thay vì đen kịt để người dùng dễ đối chiếu với ảnh gốc
    faded_bg = (img_resized * 0.25).astype(np.uint8)
    inv_mask = cv2.bitwise_not(mask_qua)
    bg_part = cv2.bitwise_and(faded_bg, faded_bg, mask=inv_mask)
    base_vis = cv2.add(segmented_vis, bg_part)

    defect_mask = cv2.bitwise_or(mask_mau, mask_vung_toi)
    overlay = base_vis.copy()
    overlay[defect_mask > 0] = [235, 45, 45]
    visual_analysis = cv2.addWeighted(base_vis, 0.65, overlay, 0.35, 0)

    # Vẽ đường viền xanh lá bao quanh ranh giới quả tách được
    vis_contours, _ = cv2.findContours(mask_qua, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(visual_analysis, vis_contours, -1, (46, 204, 113), 2)

    return {
        "brown_ratio": brown_ratio,
        "dark_ratio": dark_ratio,
        "surface_score": surface_score,
        "mean_sat": round(mean_sat, 1),
        "std_hue": round(std_hue, 1),
        "visual_analysis": Image.fromarray(visual_analysis),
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

    # 1. Phân tích định lượng bằng OpenCV
    cv_stats = analyze_opencv_features(rgb_image)
    brown_ratio = cv_stats["brown_ratio"]
    dark_ratio = cv_stats["dark_ratio"]
    surface_score = cv_stats["surface_score"]

    # 2. Suy luận Deep Learning (MobileNetV3) + Lấy xác suất tất cả các lớp
    input_tensor = preprocess(rgb_image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = F.softmax(outputs, dim=1).squeeze(0)

    # Tính tổng xác suất nhóm Tươi vs nhóm Hỏng
    fresh_prob = float(probs[0] + probs[1] + probs[2]) * 100
    rotten_prob = float(probs[3] + probs[4] + probs[5]) * 100

    conf_tensor, pred_idx = torch.max(probs, 0)
    raw_label = MODEL_CLASSES[pred_idx.item()]
    confidence = int(round(conf_tensor.item() * 100))
    is_fresh_pred = raw_label.startswith("fresh")

    # Xác định loại quả
    detected_fruit = fruit_type
    if fruit_type == "Tự động nhận diện":
        for key, display_name in FRUIT_DISPLAY_MAP.items():
            if key in raw_label:
                detected_fruit = display_name
                break

    # Tính Điểm Độ Tươi Tổng Hợp (Kết hợp 70% Deep Learning + 30% OpenCV Surface Score)
    ai_fresh_score = fresh_prob if is_fresh_pred else max(0.0, 100.0 - rotten_prob)
    freshness_index = int(round(0.7 * ai_fresh_score + 0.3 * surface_score))

    conf_threshold = 85 if strict else 65
    brown_limit = 14.0 if strict else 22.0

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

    # Phân tầng quyết định cuối cùng
    if is_fresh_pred and confidence >= conf_threshold and brown_ratio < brown_limit:
        return {
            "raw_label": raw_label,
            "fruit": detected_fruit,
            "status": "Tươi",
            "is_fresh": True,
            "confidence": confidence,
            "freshness_index": freshness_index,
            "surface_score": surface_score,
            "color": color_eval,
            "surface": surface_eval,
            "brown_ratio": brown_ratio,
            "dark_ratio": dark_ratio,
            "visual_analysis": cv_stats["visual_analysis"],
            "preservation": "5 - 7 ngày (Ngăn mát 2°C – 4°C)",
            "advice": "Hoa quả đạt độ tươi chuẩn, vỏ căng và tỷ lệ vùng sẫm màu thấp. Nên bảo quản trong ngăn mát hoặc nơi thoáng khí để duy trì độ giòn ngọt.",
            "culinary": "Thưởng thức tươi trực tiếp, làm salad trái cây hoặc ép lạnh để giữ tối đa vitamin."
        }
    elif is_fresh_pred or (freshness_index >= 48 and rotten_prob < 75):
        return {
            "raw_label": raw_label,
            "fruit": detected_fruit,
            "status": "Cần kiểm tra",
            "is_fresh": False,
            "confidence": confidence,
            "freshness_index": freshness_index,
            "surface_score": surface_score,
            "color": color_eval,
            "surface": surface_eval,
            "brown_ratio": brown_ratio,
            "dark_ratio": dark_ratio,
            "visual_analysis": cv_stats["visual_analysis"],
            "preservation": "1 - 3 ngày (Ưu tiên dùng sớm)",
            "advice": f"Phát hiện {brown_ratio}% diện tích vỏ sẫm màu hoặc độ chín đã cao. Hãy kiểm tra độ đàn hồi bằng tay và ưu tiên sử dụng trong 1–2 ngày tới.",
            "culinary": "Rất thích hợp để xay sinh tố, làm sữa chua dầm, sinh tố yến mạch hoặc nướng bánh."
        }
    else:
        return {
            "raw_label": raw_label,
            "fruit": detected_fruit,
            "status": "Kém tươi",
            "is_fresh": False,
            "confidence": confidence,
            "freshness_index": freshness_index,
            "surface_score": surface_score,
            "color": color_eval,
            "surface": surface_eval,
            "brown_ratio": brown_ratio,
            "dark_ratio": dark_ratio,
            "visual_analysis": cv_stats["visual_analysis"],
            "preservation": "Dùng ngay / Loại bỏ phần hỏng",
            "advice": "Hệ thống phát hiện dấu hiệu hư hỏng hoặc thâm nhũn rõ rệt. Cần cắt bỏ hoàn toàn vùng biến màu và kiểm tra mùi trước khi chế biến.",
            "culinary": "Chỉ tận dụng phần thịt quả còn săn chắc để sên mứt, nấu sốt hoặc ủ phân hữu cơ nếu đã hỏng nặng."
        }


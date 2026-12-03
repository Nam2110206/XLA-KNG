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
# MODULE XỬ LÝ ẢNH OPENCV (PHƯƠNG ÁN A - ĐỒNG BỘ NOTEBOOK TV3)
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
    w_moi = int(w * ty_le)
    h_moi = int(h * ty_le)
    anh_resize = cv2.resize(anh, (w_moi, h_moi), interpolation=cv2.INTER_AREA)
    anh_blur = cv2.GaussianBlur(anh_resize, (5, 5), 0)
    return anh_blur


def phan_doan_qua(anh):
    h, w = anh.shape[:2]
    anh_hsv = cv2.cvtColor(anh, cv2.COLOR_BGR2HSV)

    # 1. Tự nhận diện nền trắng studio / dataset để tách nền tức thì
    nen_trang = (anh_hsv[:, :, 1] < 25) & (anh_hsv[:, :, 2] > 235)
    nen_den = anh_hsv[:, :, 2] < 12

    if np.mean(nen_trang) > 0.15:
        mask_qua = np.where(nen_trang | nen_den, 0, 255).astype(np.uint8)
    else:
        # 2. Ảnh nền phức tạp thực tế: dùng GrabCut nhanh (3 vòng lặp)
        mask = np.zeros((h, w), np.uint8)
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        rect = (int(w * 0.08), int(h * 0.08), int(w * 0.84), int(h * 0.84))

        try:
            cv2.grabCut(anh, mask, rect, bgdModel, fgdModel, 3, cv2.GC_INIT_WITH_RECT)
            mask_qua = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except Exception:
            mask_qua = np.ones((h, w), dtype=np.uint8) * 255

        mask_qua[nen_trang | nen_den] = 0

    # 3. Khử nhiễu & lấp đầy toàn bộ ruột quả bên trong đường bao (chống cắt lẹm vết thối)
    kernel = np.ones((5, 5), np.uint8)
    mask_qua = cv2.morphologyEx(mask_qua, cv2.MORPH_CLOSE, kernel)
    mask_qua = cv2.morphologyEx(mask_qua, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask_qua, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt_lon_nhat = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt_lon_nhat) > (h * w * 0.05):
            mask_qua = np.zeros_like(mask_qua)
            cv2.drawContours(mask_qua, [cnt_lon_nhat], -1, 255, thickness=cv2.FILLED)
        else:
            mask_qua = np.ones((h, w), dtype=np.uint8) * 255
    else:
        mask_qua = np.ones((h, w), dtype=np.uint8) * 255

    return mask_qua


def tao_mask_mau(anh, mask_qua):
    anh_hsv = cv2.cvtColor(anh, cv2.COLOR_BGR2HSV)
    anh_lab = cv2.cvtColor(anh, cv2.COLOR_BGR2LAB)

    v_valid = anh_hsv[:, :, 2][mask_qua > 0]
    l_valid = anh_lab[:, :, 0][mask_qua > 0]
    a_valid = anh_lab[:, :, 1][mask_qua > 0]

    if len(v_valid) == 0:
        return np.zeros_like(mask_qua)

    # Tham chiếu vùng vỏ khỏe mạnh nhất của chính quả đó (phân vị 75%)
    v_ref = float(np.percentile(v_valid, 75))
    l_ref = float(np.percentile(l_valid, 75))
    a_ref = float(np.percentile(a_valid, 75))

    H = anh_hsv[:, :, 0].astype(np.float32)
    S = anh_hsv[:, :, 1].astype(np.float32)
    V = anh_hsv[:, :, 2].astype(np.float32)
    L = anh_lab[:, :, 0].astype(np.float32)
    A = anh_lab[:, :, 1].astype(np.float32)

    if a_ref > 145:
        # Nhóm quả vỏ đỏ / cam (táo đỏ, cam): vết thối nâu làm giảm sắc tố đỏ A và giảm sáng V, L
        mask_mau = (
            (mask_qua > 0) &
            (V < v_ref * 0.88) &
            (L < l_ref * 0.92) &
            (H >= 11) & (H <= 32) &
            (A < a_ref - 6)
        )
    else:
        # Nhóm quả vỏ vàng / xanh (chuối, táo xanh): vết thối nâu làm giảm mạnh độ sáng trong dải nâu
        mask_mau = (
            (mask_qua > 0) &
            (V < v_ref * 0.78) &
            (L < l_ref * 0.84) &
            (H >= 5) & (H <= 26) &
            (S >= 35)
        )

    mask_mau = mask_mau.astype(np.uint8) * 255
    mask_mau = cv2.morphologyEx(mask_mau, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    mask_mau = cv2.morphologyEx(mask_mau, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return mask_mau


def tao_mask_vung_toi(anh, mask_qua):
    anh_hsv = cv2.cvtColor(anh, cv2.COLOR_BGR2HSV)
    anh_lab = cv2.cvtColor(anh, cv2.COLOR_BGR2LAB)

    kenh_v = anh_hsv[:, :, 2].astype(np.float32)
    kenh_l = anh_lab[:, :, 0].astype(np.float32)

    gia_tri_v = kenh_v[mask_qua > 0]
    gia_tri_l = kenh_l[mask_qua > 0]

    if len(gia_tri_v) == 0:
        return np.zeros_like(mask_qua)

    # Tham chiếu độ sáng vùng vỏ khỏe mạnh nhất (phân vị 75%)
    v_ref = float(np.percentile(gia_tri_v, 75))
    l_ref = float(np.percentile(gia_tri_l, 75))

    # Bắt cả vùng thâm nâu bị sẫm màu tương đối lẫn vùng hoại tử đen kịt (V < 95)
    mask_vung_toi = (
        (mask_qua > 0) &
        (((kenh_v < v_ref * 0.84) & (kenh_l < l_ref * 0.88)) | (kenh_v < 95))
    ).astype(np.uint8) * 255

    mask_vung_toi = cv2.morphologyEx(mask_vung_toi, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    mask_vung_toi = cv2.morphologyEx(mask_vung_toi, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return mask_vung_toi


def tinh_ty_le_mask(mask, mask_qua):
    so_pixel_qua = np.count_nonzero(mask_qua)
    if so_pixel_qua == 0:
        return 0.0
    return round(float(np.count_nonzero(mask) / so_pixel_qua * 100), 1)


def xu_ly_anh_opencv(duong_dan):
    anh_goc = doc_anh(duong_dan)
    if anh_goc is None:
        return None

    anh_xu_ly = tien_xu_ly_anh(anh_goc)
    mask_qua = phan_doan_qua(anh_xu_ly)
    mask_mau = tao_mask_mau(anh_xu_ly, mask_qua)
    mask_vung_toi = tao_mask_vung_toi(anh_xu_ly, mask_qua)

    ty_le_mau = tinh_ty_le_mask(mask_mau, mask_qua)
    ty_le_vung_toi = tinh_ty_le_mask(mask_vung_toi, mask_qua)

    return {
        "anh_goc": anh_goc,
        "anh_xu_ly": anh_xu_ly,
        "mask_qua": mask_qua,
        "mask_mau": mask_mau,
        "mask_vung_toi": mask_vung_toi,
        "ty_le_mau": ty_le_mau,
        "ty_le_vung_toi": ty_le_vung_toi,
    }


def analyze_opencv_features(rgb_image: Image.Image, max_size: int = 360):
    img_rgb = np.array(rgb_image)
    img_bgr_raw = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    # Thực thi pipeline Phương án A đồng bộ với notebook nhóm
    anh_xu_ly = tien_xu_ly_anh(img_bgr_raw, kich_thuoc=max_size)
    mask_qua = phan_doan_qua(anh_xu_ly)
    mask_mau = tao_mask_mau(anh_xu_ly, mask_qua)
    mask_vung_toi = tao_mask_vung_toi(anh_xu_ly, mask_qua)

    brown_ratio = tinh_ty_le_mask(mask_mau, mask_qua)
    dark_ratio = tinh_ty_le_mask(mask_vung_toi, mask_qua)

    img_hsv = cv2.cvtColor(anh_xu_ly, cv2.COLOR_BGR2HSV)
    hue_vals = img_hsv[:, :, 0][mask_qua > 0]
    sat_vals = img_hsv[:, :, 1][mask_qua > 0]
    mean_sat = float(np.mean(sat_vals)) if len(sat_vals) > 0 else 128.0
    std_hue = float(np.std(hue_vals)) if len(hue_vals) > 0 else 15.0

    # Tính điểm bề mặt vỏ (0 - 100) phản ánh chính xác mức độ tổn thương
    penalty = (brown_ratio * 1.8) + (max(0.0, dark_ratio - 5.0) * 0.6)
    surface_score = int(np.clip(round(100 - penalty), 5, 100))

    # Trực quan hóa vùng tổn thương & đường bao quả
    img_vis_rgb = cv2.cvtColor(anh_xu_ly, cv2.COLOR_BGR2RGB)
    segmented_vis = cv2.bitwise_and(img_vis_rgb, img_vis_rgb, mask=mask_qua)
    faded_bg = (img_vis_rgb * 0.25).astype(np.uint8)
    inv_mask = cv2.bitwise_not(mask_qua)
    bg_part = cv2.bitwise_and(faded_bg, faded_bg, mask=inv_mask)
    base_vis = cv2.add(segmented_vis, bg_part)

    defect_mask = cv2.bitwise_or(mask_mau, mask_vung_toi)
    overlay = base_vis.copy()
    overlay[defect_mask > 0] = [235, 35, 35]
    visual_analysis = cv2.addWeighted(base_vis, 0.58, overlay, 0.42, 0)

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

    # 1. Phân tích định lượng bằng OpenCV (Phương án A: LAB + HSV tương đối)
    cv_stats = analyze_opencv_features(rgb_image)
    brown_ratio = cv_stats["brown_ratio"]
    dark_ratio = cv_stats["dark_ratio"]
    surface_score = cv_stats["surface_score"]

    # 2. Suy luận Deep Learning (MobileNetV3)
    input_tensor = preprocess(rgb_image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = F.softmax(outputs, dim=1).squeeze(0)

    fresh_prob = float(probs[0] + probs[1] + probs[2]) * 100
    rotten_prob = float(probs[3] + probs[4] + probs[5]) * 100

    conf_tensor, pred_idx = torch.max(probs, 0)
    raw_label = MODEL_CLASSES[pred_idx.item()]
    confidence = int(round(conf_tensor.item() * 100))
    is_fresh_pred = raw_label.startswith("fresh")

    detected_fruit = fruit_type
    if fruit_type == "Tự động nhận diện":
        for key, display_name in FRUIT_DISPLAY_MAP.items():
            if key in raw_label:
                detected_fruit = display_name
                break

    # Điểm Độ Tươi Tổng Hợp (70% Deep Learning + 30% OpenCV Surface Score)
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

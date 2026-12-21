import streamlit as st
import pandas as pd
from PIL import Image
from datetime import datetime
import hashlib
import io
import base64
import html
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

from model_utils import load_freshness_model, analyze_fruit_image

st.set_page_config(
    page_title="FruitCheckAI - Healthy Bites",
    page_icon="🍎",
    layout="wide"
)

# =========================================================
# CSS - GIAO DIỆN HEALTHY BITES TỐI ƯU
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Anton&family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap');

:root {
    --bg-cream: #FCF9F8;
    --crimson: #A31D18;
    --crimson-dark: #7E130F;
    --blush-main: #F4C3C9;
    --blush-inner: #E39AA3;
    --blush-card: #E9A6AE;
    --blush-light: #FFF7F8;
    --ink: #3B1D1E;
    --green-bar: #549C43;
}

html, body, p, label, input, textarea, select,
.stMarkdown, .stTextInput, .stSelectbox, .stMultiSelect, .stSlider {
    font-family: 'Be Vietnam Pro', sans-serif !important;
    color: var(--ink);
}

[data-testid="stIconMaterial"],
.material-symbols-rounded,
.material-symbols-outlined,
.material-icons {
    font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
    font-weight: normal !important;
    font-style: normal !important;
}

.stApp {
    background-color: var(--bg-cream);
}

#MainMenu, footer, header[data-testid="stHeader"] {
    visibility: hidden;
}
section[data-testid="stSidebar"] {
    display: none;
}

.main .block-container {
    max-width: 1140px;
    padding-top: 1.1rem;
    padding-bottom: 3rem;
}

.brand-wrap {
    display: flex;
    align-items: center;
    gap: 12px;
}

.brand-badge {
    width: 52px;
    height: 52px;
    border-radius: 16px;
    background: linear-gradient(135deg, #F4C3C9 0%, #E39AA3 100%);
    border: 1.5px solid #A31D18;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 30px;
    box-shadow: 0 4px 12px rgba(163, 29, 24, 0.14);
    flex-shrink: 0;
}

.brand-title {
    font-family: 'Anton', sans-serif !important;
    font-size: 36px;
    letter-spacing: 0.6px;
    color: var(--crimson);
    line-height: 1.05;
}

.brand-sub-pill {
    display: inline-block;
    margin-top: 4px;
    padding: 2px 10px;
    border-radius: 999px;
    background-color: #F4C3C9;
    color: #7E130F;
    font-size: 10.5px;
    font-weight: 800;
    letter-spacing: 2.4px;
    text-transform: uppercase;
}

div[data-testid="stHorizontalBlock"]:has(.nav-anchor) {
    background-color: var(--crimson);
    border-radius: 999px;
    padding: 5px 10px;
    box-shadow: 0 6px 16px rgba(163, 29, 24, 0.22);
    align-items: center;
}

div[data-testid="stHorizontalBlock"]:has(.nav-anchor) button {
    background: transparent !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 999px !important;
    font-weight: 800 !important;
    font-size: 12px !important;
    letter-spacing: 0.3px;
    white-space: nowrap !important;
    min-height: 36px !important;
    padding: 4px 8px !important;
    box-shadow: none !important;
}

div[data-testid="stHorizontalBlock"]:has(.nav-anchor) button:hover {
    background: rgba(255, 255, 255, 0.18) !important;
}

div[data-testid="stHorizontalBlock"]:has(.nav-anchor) button[kind="primary"],
div[data-testid="stHorizontalBlock"]:has(.nav-anchor) button[data-testid="stBaseButton-primary"] {
    background: #FFFFFF !important;
    color: var(--crimson) !important;
}

div[data-testid="stButton"] button,
div[data-testid="stFormSubmitButton"] button,
div[data-testid="stDownloadButton"] button {
    border-radius: 999px !important;
    font-weight: 700 !important;
    font-size: 14.5px !important;
    min-height: 44px !important;
    transition: all 0.16s ease !important;
}

div[data-testid="stButton"] button[kind="primary"],
div[data-testid="stButton"] button[data-testid="stBaseButton-primary"],
div[data-testid="stFormSubmitButton"] button[kind="primary"],
div[data-testid="stFormSubmitButton"] button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(180deg, #B5241E 0%, #8F1712 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    box-shadow: 0 5px 14px rgba(163, 29, 24, 0.26) !important;
}

div[data-testid="stButton"] button[kind="primary"]:hover,
div[data-testid="stFormSubmitButton"] button[kind="primary"]:hover {
    filter: brightness(1.06);
    transform: translateY(-1px);
}

div[data-testid="stButton"] button[kind="secondary"],
div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"],
div[data-testid="stDownloadButton"] button {
    background: #FFFFFF !important;
    color: var(--crimson) !important;
    border: 1.5px solid #DFA3AA !important;
    box-shadow: 0 3px 10px rgba(120, 40, 40, 0.08) !important;
}

div[data-testid="stButton"] button[kind="secondary"]:hover,
div[data-testid="stDownloadButton"] button:hover {
    background: #FFF5F6 !important;
    border-color: var(--crimson) !important;
}

.user-status-bar {
    display: flex;
    justify-content: flex-end;
    align-items: center;
    gap: 8px;
    font-size: 12.5px;
    color: #6B3B3E;
    margin: 6px 4px 12px 0;
}

.user-chip {
    background: #F4C3C9;
    color: #5E1916;
    font-weight: 700;
    padding: 3px 12px;
    border-radius: 999px;
    border: 1px solid #E39AA3;
}

[data-testid="stVerticalBlockBorderWrapper"]:has(.main-pink-board),
div[data-testid="stVerticalBlock"]:has(> div > .main-pink-board) {
    background-color: var(--blush-main) !important;
    border: 1.5px solid #C9949A !important;
    border-radius: 22px !important;
    padding: 22px 24px !important;
    box-shadow: 0 12px 28px rgba(163, 29, 24, 0.08);
    box-sizing: border-box !important;
    width: 100% !important;
}

.dashed-photo-box {
    background-color: var(--blush-inner);
    border: 2.5px dashed #FFFFFF;
    border-radius: 16px;
    min-height: 265px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 20px;
    margin-bottom: 14px;
}

.dashed-photo-box .big-fruit {
    font-size: 86px;
    line-height: 1.1;
    filter: drop-shadow(0 8px 14px rgba(90, 20, 20, 0.2));
}

.drop-hint {
    text-align: center;
    font-size: 12px;
    font-weight: 600;
    color: #6B3B3E;
    margin: 8px 0 6px 0;
}

[data-testid="stFileUploader"] {
    background: rgba(255, 255, 255, 0.85) !important;
    border: 1.5px dashed var(--crimson) !important;
    border-radius: 16px !important;
    padding: 8px 12px !important;
    box-sizing: border-box !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: transparent !important;
    padding: 10px 8px !important;
    gap: 10px !important;
}

[data-testid="stFileUploaderDropzone"] button {
    border-radius: 999px !important;
    border: 1px solid #DFA3AA !important;
    background: #FFFFFF !important;
    color: var(--crimson) !important;
    font-weight: 700 !important;
    padding: 4px 16px !important;
    min-height: 36px !important;
}

.res-card-box {
    background: #FFF8F9;
    border: 1.5px solid #E39AA3;
    border-radius: 18px;
    padding: 18px 20px;
    box-shadow: 0 8px 20px rgba(130, 40, 45, 0.08);
    margin-bottom: 12px;
}

.res-header-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 12px;
}

.status-badge-fresh {
    background: #DCFCE7;
    color: #166534;
    border: 1px solid #86EFAC;
    font-weight: 800;
    font-size: 14.5px;
    padding: 5px 14px;
    border-radius: 999px;
}

.status-badge-warn {
    background: #FEF3C7;
    color: #92400E;
    border: 1px solid #FCD34D;
    font-weight: 800;
    font-size: 14.5px;
    padding: 5px 14px;
    border-radius: 999px;
}

.status-badge-bad {
    background: #FEE2E2;
    color: #991B1B;
    border: 1px solid #FCA5A5;
    font-weight: 800;
    font-size: 14.5px;
    padding: 5px 14px;
    border-radius: 999px;
}

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin: 12px 0;
}

.kpi-mini {
    background: #FFFFFF;
    border: 1px solid #F0C4CA;
    border-radius: 12px;
    padding: 8px 10px;
    text-align: center;
}

.kpi-mini-label {
    font-size: 11px;
    color: #7A494C;
    font-weight: 600;
}

.kpi-mini-val {
    font-size: 18px;
    font-weight: 800;
    color: #A31D18;
    margin-top: 2px;
}

.detail-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 0;
    border-bottom: 1px dashed #E8B8BE;
    font-size: 13.5px;
}

.detail-row:last-child {
    border-bottom: none;
}

.note-box-preserve {
    background: #FFF0F2;
    border-left: 4px solid #A31D18;
    border-radius: 10px;
    padding: 10px 12px;
    margin-top: 10px;
    font-size: 13px;
    line-height: 1.5;
}

.note-box-culinary {
    background: #F4FBF4;
    border-left: 4px solid #4A8F3C;
    border-radius: 10px;
    padding: 10px 12px;
    margin-top: 8px;
    font-size: 13px;
    line-height: 1.5;
}

.soft-white-card {
    background: rgba(255, 255, 255, 0.9);
    border: 1px solid rgba(163, 29, 24, 0.16);
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 14px;
    box-sizing: border-box;
    width: 100%;
    word-wrap: break-word;
}

.badge-card {
    background: rgba(255, 255, 255, 0.9);
    border: 1.5px solid #E39AA3;
    border-radius: 14px;
    padding: 12px 8px;
    text-align: center;
    box-sizing: border-box;
}

.badge-locked {
    opacity: 0.48;
    filter: grayscale(80%);
}

.fruits-watermark-row {
    display: flex;
    justify-content: flex-end;
    align-items: center;
    gap: 10px;
    margin-top: -12px;
    padding-right: 10px;
    pointer-events: none;
}

.fruits-big-text {
    font-family: 'Anton', sans-serif !important;
    font-size: 62px;
    line-height: 0.95;
    color: var(--crimson);
    letter-spacing: 1px;
}

.fruits-apple-deco {
    font-size: 56px;
    line-height: 1;
}

.lot-overview-box {
    background: linear-gradient(135deg, #FFF5F6 0%, #FFEBEF 100%);
    border: 1.5px solid #D97E8A;
    border-radius: 18px;
    padding: 15px 18px;
    box-shadow: 0 8px 20px rgba(130, 40, 45, 0.08);
    margin-bottom: 12px;
}

.fruit-card-top {
    display: flex;
    gap: 14px;
    align-items: center;
    flex-wrap: wrap;
    margin-bottom: 10px;
}

.fruit-crop-wrap {
    position: relative;
    width: 112px;
    height: 112px;
    border-radius: 14px;
    overflow: hidden;
    background: #1B1213;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: center;
}

.fruit-crop-wrap img {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
}

.fruit-crop-badge {
    position: absolute;
    top: 6px;
    left: 6px;
    background: rgba(20, 14, 15, 0.86);
    color: #FFFFFF;
    font-size: 11px;
    font-weight: 800;
    padding: 2px 7px;
    border-radius: 999px;
    letter-spacing: 0.3px;
}

.fruit-id-tag {
    display: inline-block;
    background: #A31D18;
    color: #FFFFFF;
    font-size: 12px;
    font-weight: 800;
    padding: 2px 9px;
    border-radius: 999px;
    margin-right: 6px;
    vertical-align: middle;
}

.detector-pill {
    display: inline-block;
    background: #FFFFFF;
    color: #6B3B3E;
    border: 1px solid #E8B8BE;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 600;
    padding: 3px 10px;
    margin-top: 4px;
    word-break: break-word;
}

.yolo-ok-pill {
    display: inline-block;
    background: #ECFDF5;
    color: #065F46;
    border: 1px solid #A7F3D0;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 700;
    padding: 1px 8px;
    margin-left: 6px;
}

.yolo-warn-pill {
    display: inline-block;
    background: #FEF3C7;
    color: #92400E;
    border: 1px solid #FCD34D;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 700;
    padding: 1px 8px;
    margin-left: 6px;
}

.history-fruit-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 7px;
}

.history-fruit-pill {
    display: inline-block;
    font-size: 11.5px;
    font-weight: 700;
    padding: 2px 9px;
    border-radius: 999px;
    border: 1px solid rgba(0, 0, 0, 0.06);
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# SESSION STATE KHỞI TẠO
# =========================================================
defaults = {
    "page": "KIỂM TRA",
    "input_mode": "upload",
    "selected_fruit": "Tự động nhận diện",
    "result": None,
    "current_image": None,
    "last_img_hash": None,
    "last_scan_key": None,
    "uploader_key": 0,
    "history": [],
    "batch_results": [],
    "user": None,
    "users_db": {
        "demo@fruitcheck.ai": {
            "name": "Minh Anh",
            "password": "123",
            "avatar": "🍓",
            "joined": "15/10/2026",
            "weekly_goal": 14,
            "favorite_fruits": ["Táo", "Dâu tây", "Nho"]
        }
    },
    "settings": {
        "strict_mode": False,
        "auto_save": True,
        "show_culinary": True,
        "language": "Tiếng Việt"
    },
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# =========================================================
# DỮ LIỆU CẨM NANG HOA QUẢ (6 LOẠI QUẢ DATASET1)
# =========================================================
FRUIT_GUIDES = [
    {
        "name": "Táo",
        "icon": "🍎",
        "storage_type": "Ngăn mát tủ lạnh",
        "temp": "1°C – 4°C",
        "duration": "2 – 4 tuần",
        "pick_tip": "Chọn quả cầm chắc tay, vỏ căng bóng, cuống còn tươi xanh và không có vết lõm mềm.",
        "store_tip": "Bọc giấy báo hoặc để trong ngăn rau quả riêng vì táo tiết khí ethylene làm chín nhanh các quả khác."
    },
    {
        "name": "Chuối",
        "icon": "🍌",
        "storage_type": "Nhiệt độ phòng",
        "temp": "18°C – 22°C",
        "duration": "3 – 5 ngày",
        "pick_tip": "Chọn nải có màu vàng đều, điểm vài chấm nâu nhỏ là ngọt nhất, tránh quả dập nát ở đầu cuống.",
        "store_tip": "Bọc màng bọc thực phẩm quanh phần cuống nải chuối để làm chậm quá trình chín thâm."
    },
    {
        "name": "Nho",
        "icon": "🍇",
        "storage_type": "Ngăn mát tủ lạnh",
        "temp": "0°C – 4°C",
        "duration": "5 – 7 ngày",
        "pick_tip": "Chọn chùm cuống xanh, quả căng mọng có lớp phấn trắng tự nhiên phủ đều, không bị rụng cuống.",
        "store_tip": "Không rửa trước khi cất tủ lạnh; bảo quản nguyên chùm trong hộp kín có lót khăn giấy hút ẩm."
    },
    {
        "name": "Xoài",
        "icon": "🥭",
        "storage_type": "Nhiệt độ phòng",
        "temp": "15°C – 20°C",
        "duration": "4 – 6 ngày",
        "pick_tip": "Vỏ căng, phần đầu cuống hơi ửng vàng, ấn nhẹ thấy độ đàn hồi vừa phải và có mùi thơm dịu.",
        "store_tip": "Để nhiệt độ phòng cho đến khi chín hẳn rồi mới chuyển vào ngăn mát tủ lạnh."
    },
    {
        "name": "Cam / Quýt",
        "icon": "🍊",
        "storage_type": "Ngăn mát tủ lạnh",
        "temp": "4°C – 7°C",
        "duration": "1 – 2 tuần",
        "pick_tip": "Quả nặng tay, vỏ mỏng mịn, màu cam tươi sáng và có mùi tinh dầu thơm nhẹ ở phần cuống.",
        "store_tip": "Để nơi thoáng khí hoặc túi lưới trong ngăn mát, tránh bọc túi nilon kín gây đọng hơi nước."
    },
    {
        "name": "Dâu tây",
        "icon": "🍓",
        "storage_type": "Ngăn mát tủ lạnh",
        "temp": "2°C – 4°C",
        "duration": "3 – 5 ngày",
        "pick_tip": "Ưu tiên quả đỏ mọng toàn thân, đài lá xanh tươi, không bị rỉ nước hay mốc trắng ở đáy hộp.",
        "store_tip": "Không rửa trước khi cất tủ lạnh; lót khăn giấy khô dưới đáy hộp kín để hút ẩm."
    },
]

# =========================================================
# HÀM HỖ TRỢ & KẾT NỐI MODEL_UTILS (YOLOV8 + EFFICIENTNETV2B0 + OPENCV)
# =========================================================
def _esc(val) -> str:
    """Escape văn bản động trước khi nhúng vào HTML (tránh vỡ thẻ khi chuỗi lỗi có <, >)."""
    return html.escape(str("" if val is None else val), quote=True)


def _status_meta(status: str):
    """Trả về (badge_cls, badge_icon, border_hex, pill_bg, pill_fg) theo trạng thái."""
    if status == "Tươi":
        return "status-badge-fresh", "✅", "#22C55E", "#DCFCE7", "#166534"
    if status == "Cần kiểm tra":
        return "status-badge-warn", "⚠️", "#F59E0B", "#FEF3C7", "#92400E"
    if status == "Kém tươi":
        return "status-badge-bad", "🚨", "#EF4444", "#FEE2E2", "#991B1B"
    return "status-badge-bad", "🚫", "#DC2626", "#FEE2E2", "#991B1B"


def image_to_jpeg_bytes(img: Image.Image, max_size=(110, 110), quality=82) -> bytes:
    thumb = img.convert("RGB").copy()
    thumb.thumbnail(max_size)
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def image_to_base64(img: Image.Image, max_size=(110, 110), quality=80) -> str:
    return base64.b64encode(image_to_jpeg_bytes(img, max_size=max_size, quality=quality)).decode()


def crop_fruit_thumbnail(vis_img, bbox_xyxy, pad=6, max_size=(220, 220), quality=86):
    """
    Cắt ảnh riêng cho từng quả từ bản đồ `visual_analysis` theo `bbox_xyxy`
    (cùng hệ tọa độ xử lý với model_utils.py).
    Trả về (crop_pil, jpeg_bytes, b64_str).
    """
    if vis_img is None or not bbox_xyxy or len(bbox_xyxy) != 4:
        return None, None, ""
    try:
        vw, vh = vis_img.size
        x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
        x1 = max(0, min(vw - 1, x1 - pad))
        y1 = max(0, min(vh - 1, y1 - pad))
        x2 = max(x1 + 1, min(vw, x2 + pad))
        y2 = max(y1 + 1, min(vh, y2 + pad))
        if x2 <= x1 or y2 <= y1:
            return None, None, ""
        crop_pil = vis_img.convert("RGB").crop((x1, y1, x2, y2))
        jpeg_bytes = image_to_jpeg_bytes(crop_pil, max_size=max_size, quality=quality)
        b64_str = base64.b64encode(jpeg_bytes).decode()
        return crop_pil, jpeg_bytes, b64_str
    except Exception:
        return None, None, ""


def format_per_fruit_summary(per_fruit) -> str:
    """Chuyển danh sách dict `per_fruit` thành chuỗi dễ đọc khi xuất CSV."""
    if not isinstance(per_fruit, list) or not per_fruit:
        return ""
    parts = []
    for pf in per_fruit:
        if not isinstance(pf, dict):
            continue
        fid = pf.get("fruit_id", "?")
        name = pf.get("fruit_name", "Không xác định")
        status = pf.get("status", "-")
        f_idx = pf.get("freshness_index", 0)
        conf = pf.get("confidence", 0)
        surf = pf.get("surface_score", 0)
        br = pf.get("brown_ratio", 0.0)
        dk = pf.get("dark_ratio", 0.0)
        ml = pf.get("mold_ratio", 0.0)
        yolo_txt = ""
        if pf.get("yolo_label"):
            yolo_txt = f", YOLO {pf['yolo_label']} {pf.get('yolo_conf', 0)}%"
            if pf.get("yolo_cnn_conflict"):
                yolo_txt += " (lệch)"
        parts.append(
            f"Q{fid}: {name} | {status} "
            f"(Tươi {f_idx}/100, AI {conf}%, Bề mặt {surf}/100, "
            f"Nâu {br}%, Tối {dk}%, Mốc {ml}%{yolo_txt})"
        )
    return " ; ".join(parts)


def format_lot_summary(lot_summary) -> str:
    """Chuyển dict `lot_summary` thành chuỗi gọn khi xuất CSV."""
    if not isinstance(lot_summary, dict) or not lot_summary:
        return ""
    return (
        f"{lot_summary.get('total', 0)} quả "
        f"({lot_summary.get('fresh', 0)} Tươi, "
        f"{lot_summary.get('warn', 0)} Cần kiểm tra, "
        f"{lot_summary.get('bad', 0)} Kém tươi, "
        f"TB {lot_summary.get('avg_freshness', 0)}/100)"
    )


def _build_fruit_card_html(pf: dict, res: dict, crop_b64: str, show_culinary: bool = True) -> str:
    """Sinh HTML cho 1 thẻ chi tiết quả (Q1, Q2, ...), dùng chung cho cả ảnh đơn lẫn ảnh nhiều quả."""
    fid = pf.get("fruit_id", 1)
    name = pf.get("fruit_name") or res.get("fruit", "Không xác định")
    status = pf.get("status") or res.get("status", "Cần kiểm tra")
    f_idx = pf.get("freshness_index", res.get("freshness_index", 0))
    conf = pf.get("confidence", res.get("confidence", 0))
    surf_score = pf.get("surface_score", res.get("surface_score", 0))
    color_txt = pf.get("color") or res.get("color", "Không có dữ liệu")
    surface_txt = pf.get("surface") or res.get("surface", f"{surf_score}/100 điểm")
    brown_r = pf.get("brown_ratio", res.get("brown_ratio", 0.0))
    dark_r = pf.get("dark_ratio", res.get("dark_ratio", 0.0))
    mold_r = pf.get("mold_ratio", res.get("mold_ratio", 0.0))
    n_def = pf.get("num_defects", res.get("num_defects", 0))
    preservation = pf.get("preservation") or res.get("preservation", "Không áp dụng")
    advice = pf.get("advice") or res.get("advice", "")
    culinary = pf.get("culinary") or res.get("culinary", "")

    badge_cls, badge_icon, border_hex, _, _ = _status_meta(status)

    if crop_b64:
        crop_html = (
            f'<div class="fruit-crop-wrap" style="border:2px solid {border_hex};">'
            f'<img src="data:image/jpeg;base64,{crop_b64}" alt="Q{_esc(fid)}" />'
            f'<span class="fruit-crop-badge">Q{_esc(fid)}</span>'
            f'</div>'
        )
    else:
        crop_html = (
            f'<div class="fruit-crop-wrap" style="border:2px solid {border_hex}; color:#FFF; font-weight:800; font-size:20px;">'
            f'Q{_esc(fid)}'
            f'</div>'
        )

    yolo_row = ""
    if pf.get("yolo_label"):
        y_label = _esc(pf.get("yolo_label"))
        y_conf = _esc(pf.get("yolo_conf", 0))
        if pf.get("yolo_cnn_conflict"):
            y_pill = '<span class="yolo-warn-pill">⚠️ Lệch nhãn với CNN</span>'
        else:
            y_pill = '<span class="yolo-ok-pill">✅ Đã đối chiếu</span>'
        yolo_row = (
            f'<div class="detail-row">'
            f'<span>🎯 <b>Đối chiếu YOLO:</b></span>'
            f'<span><code>{y_label}</code> ({y_conf}%){y_pill}</span>'
            f'</div>'
        )

    culinary_block = ""
    if show_culinary and culinary:
        culinary_block = (
            f'<div class="note-box-culinary">'
            f'🍽️ <b>Gợi ý chế biến:</b> {_esc(culinary)}'
            f'</div>'
        )

    return (
        f'<div class="res-card-box">'
        f'<div class="fruit-card-top">'
        f'{crop_html}'
        f'<div style="flex:1; min-width:190px;">'
        f'<div class="res-header-row" style="margin-bottom:8px;">'
        f'<span style="font-size:16.5px; font-weight:800; color:#3B1D1E;">'
        f'<span class="fruit-id-tag">Q{_esc(fid)}</span>{_esc(name)}'
        f'</span>'
        f'<span class="{badge_cls}">{badge_icon} {_esc(status)}</span>'
        f'</div>'
        f'<div class="kpi-grid" style="margin:6px 0 0 0;">'
        f'<div class="kpi-mini"><div class="kpi-mini-label">Chỉ số tươi</div><div class="kpi-mini-val">{_esc(f_idx)}/100</div></div>'
        f'<div class="kpi-mini"><div class="kpi-mini-label">Độ tin cậy AI</div><div class="kpi-mini-val">{_esc(conf)}%</div></div>'
        f'<div class="kpi-mini"><div class="kpi-mini-label">Điểm bề mặt</div><div class="kpi-mini-val">{_esc(surf_score)}/100</div></div>'
        f'</div>'
        f'</div>'
        f'</div>'
        f'<div class="detail-row"><span>🎨 <b>Đánh giá màu sắc:</b></span><span>{_esc(color_txt)}</span></div>'
        f'<div class="detail-row"><span>✨ <b>Tình trạng bề mặt:</b></span><span>{_esc(surface_txt)}</span></div>'
        f'<div class="detail-row"><span>🟤 <b>Đốm nâu / Vùng tối / Mốc:</b></span><span><b>{_esc(brown_r)}%</b> · <b>{_esc(dark_r)}%</b> · <b>{_esc(mold_r)}%</b> ({_esc(n_def)} vết)</span></div>'
        f'{yolo_row}'
        f'<div class="detail-row"><span>❄️ <b>Thời gian bảo quản:</b></span><span style="color:#A31D18; font-weight:700;">{_esc(preservation)}</span></div>'
        f'<div class="note-box-preserve">💡 <b>Khuyến nghị bảo quản:</b> {_esc(advice)}</div>'
        f'{culinary_block}'
        f'</div>'
    )


def convert_batch_to_excel(df_results: pd.DataFrame, thumbnails: list = None) -> bytes:
    """Chuyển DataFrame kết quả (1 dòng = 1 quả) sang Excel (.xlsx) và nhúng trực tiếp ảnh vào cột C."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_results.to_excel(writer, index=False, sheet_name="Ket_qua_chi_tiet")

        valid_statuses = {"Tươi", "Cần kiểm tra", "Kém tươi"}
        if "Trạng thái" in df_results.columns:
            valid_mask = df_results["Trạng thái"].isin(valid_statuses)
            n_fresh = int((df_results["Trạng thái"] == "Tươi").sum())
            n_warn = int((df_results["Trạng thái"] == "Cần kiểm tra").sum())
            n_bad = int((df_results["Trạng thái"] == "Kém tươi").sum())
            n_other = int((~valid_mask).sum())
        else:
            valid_mask = pd.Series([False] * len(df_results))
            n_fresh = n_warn = n_bad = n_other = 0

        if "STT" in df_results.columns:
            total_images = int(df_results["STT"].nunique())
        elif "Tên file ảnh" in df_results.columns:
            total_images = int(df_results["Tên file ảnh"].nunique())
        else:
            total_images = len(df_results)

        if "Mã quả" in df_results.columns:
            total_fruits = int(df_results["Mã quả"].astype(str).str.startswith("Q").sum())
        else:
            total_fruits = int(valid_mask.sum())

        if valid_mask.any() and "Chỉ số tươi (/100)" in df_results.columns:
            valid_scores = pd.to_numeric(
                df_results.loc[valid_mask, "Chỉ số tươi (/100)"], errors="coerce"
            ).dropna()
            avg_score_str = f"{round(float(valid_scores.mean()), 1)}/100" if len(valid_scores) > 0 else "0/100"
        else:
            avg_score_str = "0/100"

        summary_data = {
            "Chỉ tiêu": [
                "Tổng số ảnh đã kiểm tra",
                "Tổng số quả phát hiện",
                "Số quả Tươi",
                "Số quả Cần kiểm tra",
                "Số quả Kém tươi",
                "Ảnh không phát hiện / Lỗi",
                "Chỉ số tươi trung bình (các quả hợp lệ)",
                "Thời gian xuất báo cáo",
            ],
            "Giá trị": [
                total_images,
                total_fruits,
                n_fresh,
                n_warn,
                n_bad,
                n_other,
                avg_score_str,
                datetime.now().strftime("%H:%M:%S %d/%m/%Y"),
            ],
        }
        pd.DataFrame(summary_data).to_excel(writer, index=False, sheet_name="Tong_hop")

        header_fill = PatternFill(start_color="A31D18", end_color="A31D18", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True, size=11)
        zebra_fill = PatternFill(start_color="FFF6F7", end_color="FFF6F7", fill_type="solid")
        thin_side = Side(style="thin", color="E5C3C8")
        cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

        status_fills = {
            "Tươi": (PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid"), Font(color="166534", bold=True)),
            "Cần kiểm tra": (PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid"), Font(color="92400E", bold=True)),
            "Kém tươi": (PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid"), Font(color="991B1B", bold=True)),
            "Không nhận dc ảnh": (PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid"), Font(color="991B1B", bold=True)),
            "Lỗi": (PatternFill(start_color="F3F4F6", end_color="F3F4F6", fill_type="solid"), Font(color="374151", bold=True)),
        }

        for sheet_name in writer.sheets:
            ws = writer.sheets[sheet_name]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            ws.row_dimensions[1].height = 28

            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                cell.border = cell_border

            status_col_idx = None
            for col in ws.columns:
                col_letter = col[0].column_letter
                hdr_val = str(col[0].value or "")
                if hdr_val == "Trạng thái":
                    status_col_idx = col[0].col_idx
                max_len = len(hdr_val)
                for row_cell in col[1:]:
                    val_str = str(row_cell.value or "")
                    max_len = max(max_len, len(val_str))
                    row_cell.border = cell_border
                    is_long = hdr_val in ("Khuyến nghị", "Gợi ý chế biến", "Thời gian bảo quản")
                    row_cell.alignment = Alignment(
                        horizontal="left" if is_long or hdr_val in ("Tên file ảnh", "Loại quả nhận diện", "Đối chiếu YOLO", "Chỉ tiêu") else "center",
                        vertical="center",
                        wrap_text=is_long,
                    )
                    if row_cell.row % 2 == 1:
                        row_cell.fill = zebra_fill
                ws.column_dimensions[col_letter].width = min(max(max_len + 4, 12), 44)

            if status_col_idx is not None:
                for r_idx in range(2, ws.max_row + 1):
                    c = ws.cell(row=r_idx, column=status_col_idx)
                    style_pair = status_fills.get(str(c.value or ""))
                    if style_pair:
                        c.fill, c.font = style_pair

        ws_detail = writer.sheets["Ket_qua_chi_tiet"]
        ws_detail.column_dimensions["C"].width = 16

        if thumbnails:
            for idx, img_bytes in enumerate(thumbnails, start=2):
                if img_bytes:
                    ws_detail.row_dimensions[idx].height = 68
                    try:
                        pil_sz = Image.open(io.BytesIO(img_bytes))
                        pw, ph = pil_sz.size
                        scale = min(78.0 / max(1, pw), 78.0 / max(1, ph))
                        xl_img = XLImage(io.BytesIO(img_bytes))
                        xl_img.width = max(16, int(round(pw * scale)))
                        xl_img.height = max(16, int(round(ph * scale)))
                        ws_detail.add_image(xl_img, f"C{idx}")
                    except Exception:
                        pass

    return output.getvalue()


@st.cache_resource(show_spinner="Đang nạp mô hình EfficientNetV2B0...")
def get_cached_model():
    return load_freshness_model()


def run_analysis(image: Image.Image, fruit_type: str = "Tự động nhận diện", strict: bool = False):
    model, preprocess, device = get_cached_model()
    return analyze_fruit_image(
        image=image,
        model=model,
        preprocess=preprocess,
        device=device,
        fruit_type=fruit_type,
        strict=strict
    )


# =========================================================
# HEADER: LOGO + PILL NAVBAR
# =========================================================
head_left, head_pill = st.columns([1.0, 1.65], vertical_alignment="center")

with head_left:
    st.markdown(
        '<div class="brand-wrap">'
        '<div class="brand-badge">🍏</div>'
        '<div>'
        '<div class="brand-title">FruitCheckAI</div>'
        '<div class="brand-sub-pill">HEALTHY BITES</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True
    )

with head_pill:
    st.markdown('<span class="nav-anchor"></span>', unsafe_allow_html=True)
    n1, n2, n3, n4, n5, n6 = st.columns([1, 1, 0.95, 1.05, 1.05, 0.65])
    nav_buttons = [
        (n1, "TỔNG QUAN", "TỔNG QUAN"),
        (n2, "KIỂM TRA", "KIỂM TRA"),
        (n3, "LỊCH SỬ", "LỊCH SỬ"),
        (n4, "CẨM NANG", "CẨM NANG"),
        (n5, "TÀI KHOẢN", "TÀI KHOẢN"),
        (n6, "⚙️", "CÀI ĐẶT"),
    ]
    for col, label, target in nav_buttons:
        with col:
            btn_type = "primary" if st.session_state.page == target else "secondary"
            if st.button(label, key=f"nav_{target}", type=btn_type, use_container_width=True):
                st.session_state.page = target
                st.rerun()

if st.session_state.user:
    u = st.session_state.user
    st.markdown(
        f'<div class="user-status-bar">'
        f'<span>Đang đăng nhập:</span>'
        f'<span class="user-chip">{u["avatar"]} {u["name"]}</span>'
        f'</div>',
        unsafe_allow_html=True
    )
else:
    st.markdown(
        '<div class="user-status-bar">'
        '<span>Chế độ khách · Vào mục <b>TÀI KHOẢN</b> để lưu hồ sơ & tích điểm</span>'
        '</div>',
        unsafe_allow_html=True
    )

# =========================================================
# TRANG 1: KIỂM TRA ĐỘ TƯƠI (ĐƠN ẢNH + CAMERA + HÀNG LOẠT EXCEL)
# =========================================================
def render_scanner():
    with st.container(border=True):
        st.markdown('<span class="main-pink-board"></span>', unsafe_allow_html=True)

        fruit_options = [
            "Tự động nhận diện",
            "🍎 Táo",
            "🍌 Chuối",
            "🍇 Nho",
            "🥭 Xoài",
            "🍊 Cam / Quýt",
            "🍓 Dâu tây",
        ]
        default_idx = (
            fruit_options.index(st.session_state.selected_fruit)
            if st.session_state.selected_fruit in fruit_options else 0
        )

        m1, m2, m3 = st.columns(3, gap="small")
        with m1:
            t1 = "primary" if st.session_state.input_mode == "upload" else "secondary"
            if st.button("📁 Tải 1 ảnh", key="mode_upload", type=t1, use_container_width=True):
                st.session_state.input_mode = "upload"
                st.rerun()
        with m2:
            t2 = "primary" if st.session_state.input_mode == "camera" else "secondary"
            if st.button("📸 Chụp ảnh", key="mode_cam", type=t2, use_container_width=True):
                st.session_state.input_mode = "camera"
                st.rerun()
        with m3:
            t3 = "primary" if st.session_state.input_mode == "batch" else "secondary"
            if st.button("📦 Chạy hàng loạt (Excel)", key="mode_batch", type=t3, use_container_width=True):
                st.session_state.input_mode = "batch"
                st.rerun()

        st.write("")

        # =========================================================
        # CHẾ ĐỘ 1: CHẠY HÀNG LOẠT NHIỀU ẢNH & XUẤT EXCEL CÓ ẢNH
        # =========================================================
        if st.session_state.input_mode == "batch":
            c_opt, c_up = st.columns([1, 1.6], gap="medium")
            with c_opt:
                chosen_fruit = st.selectbox(
                    "Loại quả mặc định cho lô ảnh",
                    fruit_options,
                    index=default_idx,
                )
                st.session_state.selected_fruit = chosen_fruit
                st.info(
                    "💡 Chọn cùng lúc nhiều ảnh (JPG, PNG, WEBP). "
                    "Hệ thống tách riêng từng quả (YOLO/GrabCut + EfficientNetV2B0 + OpenCV), hiển thị mỗi dòng 1 quả kèm ảnh cắt riêng và xuất báo cáo Excel."
                )

            with c_up:
                batch_files = st.file_uploader(
                    "Chọn nhiều ảnh hoa quả cùng lúc",
                    type=["jpg", "jpeg", "png", "webp"],
                    accept_multiple_files=True,
                )

            if batch_files:
                if st.button(f"🚀 Bắt đầu phân tích {len(batch_files)} ảnh", type="primary", use_container_width=True):
                    try:
                        get_cached_model()
                    except Exception as e:
                        st.error(f"❌ Không thể nạp mô hình AI: {e}")
                        return

                    progress_bar = st.progress(0, text="Đang khởi tạo mô hình AI...")
                    batch_rows = []
                    total_files = len(batch_files)

                    for idx, f in enumerate(batch_files, start=1):
                        progress_bar.progress(
                            idx / total_files,
                            text=f"Đang xử lý ({idx}/{total_files}): {f.name}"
                        )
                        try:
                            img = Image.open(f).convert("RGB")
                            res = run_analysis(
                                img,
                                fruit_type=st.session_state.selected_fruit,
                                strict=st.session_state.settings["strict_mode"]
                            )

                            full_thumb_bytes = image_to_jpeg_bytes(img, max_size=(96, 96), quality=85)
                            full_thumb_b64 = base64.b64encode(full_thumb_bytes).decode()
                            per_fruit = res.get("per_fruit") or []
                            vis_img = res.get("visual_analysis")

                            if per_fruit:
                                for pf in per_fruit:
                                    _, c_bytes, c_b64 = crop_fruit_thumbnail(
                                        vis_img, pf.get("bbox_xyxy"), pad=6, max_size=(120, 120), quality=86
                                    )
                                    row_bytes = c_bytes or full_thumb_bytes
                                    row_b64 = c_b64 or full_thumb_b64
                                    yolo_txt = "-"
                                    if pf.get("yolo_label"):
                                        yolo_txt = f"{pf['yolo_label']} ({pf.get('yolo_conf', 0)}%)"
                                        if pf.get("yolo_cnn_conflict"):
                                            yolo_txt += " - Lệch nhãn"

                                    batch_rows.append({
                                        "STT": idx,
                                        "Tên file ảnh": f.name,
                                        "Ảnh mẫu": "",
                                        "Mã quả": f"Q{pf.get('fruit_id', 1)}",
                                        "Loại quả nhận diện": pf.get("fruit_name", res["fruit"]),
                                        "Số quả trong ảnh": res.get("fruit_count", len(per_fruit)),
                                        "Trạng thái": pf.get("status", res["status"]),
                                        "Chỉ số tươi (/100)": pf.get("freshness_index", res.get("freshness_index", 0)),
                                        "Độ tin cậy AI (%)": pf.get("confidence", res["confidence"]),
                                        "Điểm bề mặt (/100)": pf.get("surface_score", res.get("surface_score", 0)),
                                        "Tỷ lệ đốm nâu (%)": pf.get("brown_ratio", 0.0),
                                        "Tỷ lệ vùng tối (%)": pf.get("dark_ratio", 0.0),
                                        "Tỷ lệ nấm mốc (%)": pf.get("mold_ratio", 0.0),
                                        "Số vết hỏng": pf.get("num_defects", 0),
                                        "Đối chiếu YOLO": yolo_txt,
                                        "Thời gian bảo quản": pf.get("preservation", res["preservation"]),
                                        "Khuyến nghị": pf.get("advice", res["advice"]),
                                        "Gợi ý chế biến": pf.get("culinary", res["culinary"]),
                                        "_img_bytes": row_bytes,
                                        "_preview_uri": f"data:image/jpeg;base64,{row_b64}",
                                    })
                            else:
                                batch_rows.append({
                                    "STT": idx,
                                    "Tên file ảnh": f.name,
                                    "Ảnh mẫu": "",
                                    "Mã quả": "-",
                                    "Loại quả nhận diện": res["fruit"],
                                    "Số quả trong ảnh": 0,
                                    "Trạng thái": res["status"],
                                    "Chỉ số tươi (/100)": res.get("freshness_index", 0),
                                    "Độ tin cậy AI (%)": res["confidence"],
                                    "Điểm bề mặt (/100)": res.get("surface_score", 0),
                                    "Tỷ lệ đốm nâu (%)": res.get("brown_ratio", 0.0),
                                    "Tỷ lệ vùng tối (%)": res.get("dark_ratio", 0.0),
                                    "Tỷ lệ nấm mốc (%)": res.get("mold_ratio", 0.0),
                                    "Số vết hỏng": res.get("num_defects", 0),
                                    "Đối chiếu YOLO": "-",
                                    "Thời gian bảo quản": res["preservation"],
                                    "Khuyến nghị": res["advice"],
                                    "Gợi ý chế biến": res["culinary"],
                                    "_img_bytes": full_thumb_bytes,
                                    "_preview_uri": f"data:image/jpeg;base64,{full_thumb_b64}",
                                })

                            if st.session_state.settings["auto_save"]:
                                history_item = {
                                    k: v for k, v in res.items()
                                    if k not in ("visual_analysis", "top3")
                                }
                                st.session_state.history.insert(0, {
                                    "time": datetime.now().strftime("%H:%M · %d/%m/%Y"),
                                    "thumb": full_thumb_b64,
                                    **history_item
                                })
                        except Exception as e:
                            batch_rows.append({
                                "STT": idx,
                                "Tên file ảnh": f.name,
                                "Ảnh mẫu": "",
                                "Mã quả": "-",
                                "Loại quả nhận diện": "Lỗi đọc ảnh",
                                "Số quả trong ảnh": 0,
                                "Trạng thái": "Lỗi",
                                "Chỉ số tươi (/100)": 0,
                                "Độ tin cậy AI (%)": 0,
                                "Điểm bề mặt (/100)": 0,
                                "Tỷ lệ đốm nâu (%)": 0.0,
                                "Tỷ lệ vùng tối (%)": 0.0,
                                "Tỷ lệ nấm mốc (%)": 0.0,
                                "Số vết hỏng": 0,
                                "Đối chiếu YOLO": "-",
                                "Thời gian bảo quản": "-",
                                "Khuyến nghị": f"Không thể xử lý file: {e}",
                                "Gợi ý chế biến": "-",
                                "_img_bytes": None,
                                "_preview_uri": None,
                            })

                    progress_bar.empty()
                    st.session_state.batch_results = batch_rows
                    st.success(f"✅ Đã phân tích xong {total_files} ảnh!")

            if st.session_state.batch_results:
                raw_df = pd.DataFrame(st.session_state.batch_results)
                thumbnails = raw_df["_img_bytes"].tolist() if "_img_bytes" in raw_df.columns else []

                df_for_excel = raw_df.drop(columns=["_img_bytes", "_preview_uri"], errors="ignore")
                df_for_web = raw_df.drop(columns=["_img_bytes", "Ảnh mẫu"], errors="ignore")
                if "_preview_uri" in df_for_web.columns:
                    df_for_web.insert(2, "Ảnh mẫu", df_for_web.pop("_preview_uri"))

                n_imgs = int(raw_df["STT"].nunique()) if "STT" in raw_df.columns else len(df_for_web)
                n_fruits = (
                    int(raw_df["Mã quả"].astype(str).str.startswith("Q").sum())
                    if "Mã quả" in raw_df.columns
                    else len(df_for_web)
                )
                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("Tổng ảnh", n_imgs)
                k2.metric("Tổng quả", n_fruits)
                k3.metric("✅ Tươi", int((df_for_web["Trạng thái"] == "Tươi").sum()))
                k4.metric("⚠️ Cần kiểm tra", int((df_for_web["Trạng thái"] == "Cần kiểm tra").sum()))
                k5.metric("🚨 Kém tươi", int((df_for_web["Trạng thái"] == "Kém tươi").sum()))

                st.dataframe(
                    df_for_web,
                    column_config={
                        "Ảnh mẫu": st.column_config.ImageColumn("Ảnh mẫu", width="small")
                    },
                    use_container_width=True,
                    hide_index=True,
                )

                excel_bytes = convert_batch_to_excel(df_for_excel, thumbnails=thumbnails)
                file_name = f"FruitCheckAI_Batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"

                b_dl, b_clr = st.columns([2, 1])
                with b_dl:
                    st.download_button(
                        label="📥 Tải báo cáo Excel kèm ảnh (.xlsx)",
                        data=excel_bytes,
                        file_name=file_name,
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        type="primary",
                        use_container_width=True,
                    )
                with b_clr:
                    if st.button("🗑️ Xóa kết quả lô", use_container_width=True):
                        st.session_state.batch_results = []
                        st.rerun()

            st.markdown(
                '<div class="fruits-watermark-row">'
                '<span class="fruits-big-text">FRUITS</span>'
                '<span class="fruits-apple-deco">🍎</span>'
                '</div>',
                unsafe_allow_html=True
            )
            return

        # =========================================================
        # CHẾ ĐỘ 2: ĐƠN ẢNH / CAMERA (HIỂN THỊ CHI TIẾT TỪNG QUẢ Q1, Q2...)
        # =========================================================
        col_left, col_right = st.columns([1, 1.15], gap="large")

        with col_left:
            chosen_fruit = st.selectbox(
                "Loại hoa quả kiểm tra",
                fruit_options,
                index=default_idx,
                label_visibility="collapsed"
            )
            st.session_state.selected_fruit = chosen_fruit

            if st.session_state.current_image is not None:
                st.image(st.session_state.current_image, caption="Ảnh mẫu kiểm tra", use_container_width=True)
            else:
                st.markdown(
                    '<div class="dashed-photo-box">'
                    '<div class="big-fruit">🍎</div>'
                    '<div style="color:#FFF; font-weight:700; font-size:14.5px; margin-top:8px;">Khung xem trước ảnh hoa quả</div>'
                    '</div>',
                    unsafe_allow_html=True
                )

            u_key = f"media_input_{st.session_state.input_mode}_{st.session_state.uploader_key}"
            if st.session_state.input_mode == "upload":
                st.markdown('<div class="drop-hint">Chọn hoặc kéo thả ảnh JPG, PNG, WEBP vào khung bên dưới</div>', unsafe_allow_html=True)
                uploaded_file = st.file_uploader(
                    "Chọn ảnh hoa quả",
                    type=["jpg", "jpeg", "png", "webp"],
                    key=u_key,
                    label_visibility="collapsed"
                )
            else:
                st.markdown('<div class="drop-hint">Cho phép truy cập Camera để chụp ảnh trực tiếp</div>', unsafe_allow_html=True)
                uploaded_file = st.camera_input(
                    "Chụp ảnh hoa quả",
                    key=u_key,
                    label_visibility="collapsed"
                )

            if uploaded_file is not None:
                raw_bytes = uploaded_file.getvalue()
                img_hash = hashlib.md5(raw_bytes).hexdigest()
                scan_key = f"{img_hash}|{st.session_state.selected_fruit}|{st.session_state.settings['strict_mode']}"

                if scan_key != st.session_state.last_scan_key:
                    try:
                        image = Image.open(uploaded_file).convert("RGB")
                        with st.spinner("Đang định vị từng quả (YOLO/GrabCut) & đánh giá độ tươi bằng Hybrid AI..."):
                            res = run_analysis(
                                image,
                                fruit_type=st.session_state.selected_fruit,
                                strict=st.session_state.settings["strict_mode"]
                            )

                        is_new_image = (img_hash != st.session_state.last_img_hash)
                        st.session_state.current_image = image
                        st.session_state.result = res
                        st.session_state.last_img_hash = img_hash
                        st.session_state.last_scan_key = scan_key

                        if is_new_image and st.session_state.settings["auto_save"]:
                            history_item = {
                                k: v for k, v in res.items()
                                if k not in ("visual_analysis", "top3")
                            }
                            entry = {
                                "time": datetime.now().strftime("%H:%M · %d/%m/%Y"),
                                "thumb": image_to_base64(image),
                                **history_item
                            }
                            st.session_state.history.insert(0, entry)

                        st.rerun()
                    except Exception as e:
                        st.error(f"❌ Lỗi phân tích ảnh: {e}")

            if st.session_state.current_image is not None:
                if st.button("🔄 Xóa ảnh & kiểm tra mẫu mới", key="reset_scan", use_container_width=True):
                    st.session_state.current_image = None
                    st.session_state.result = None
                    st.session_state.last_img_hash = None
                    st.session_state.last_scan_key = None
                    st.session_state.uploader_key += 1
                    st.rerun()

        with col_right:
            res = st.session_state.result
            if res is not None:
                per_fruit = res.get("per_fruit") or []
                vis_img = res.get("visual_analysis")
                det_label = res.get("detector") or "GrabCut"
                show_culinary = st.session_state.settings.get("show_culinary", True)
                badge_cls, badge_icon, _, _, _ = _status_meta(res["status"])

                if res["status"] == "Không nhận dc ảnh" or not per_fruit:
                    det_line = (
                        f'<div class="detector-pill">🛰️ Bộ dò: {_esc(det_label)}</div>'
                        if res.get("detector")
                        else ""
                    )
                    warn_html = (
                        f'<div class="res-card-box">'
                        f'<div class="res-header-row">'
                        f'<span style="font-size:17px; font-weight:800; color:#3B1D1E;">🔍 Báo cáo phân tích Hybrid AI</span>'
                        f'<span class="{badge_cls}">{badge_icon} {_esc(res["status"])}</span>'
                        f'</div>'
                        f'<div class="detail-row"><span>🍓 <b>Loại quả nhận diện:</b></span><span><b>{_esc(res.get("fruit", "Không xác định"))}</b></span></div>'
                        f'<div class="note-box-preserve">💡 <b>Thông báo:</b> {_esc(res.get("advice", ""))}</div>'
                        f'{det_line}'
                        f'</div>'
                    )
                    st.markdown(warn_html, unsafe_allow_html=True)

                    if res.get("top3"):
                        with st.expander("📊 Xem Top 3 xác suất dự đoán của EfficientNetV2B0", expanded=False):
                            for label_name, prob_pct in res["top3"]:
                                st.progress(min(max(int(round(prob_pct)), 0), 100), text=f"{label_name}: {prob_pct}%")
                else:
                    if len(per_fruit) == 1:
                        header_html = (
                            f'<div class="lot-overview-box" style="padding:11px 16px;">'
                            f'<div class="res-header-row" style="margin-bottom:0;">'
                            f'<span style="font-size:16px; font-weight:800; color:#3B1D1E;">🔍 Báo cáo chi tiết theo từng quả (1 quả)</span>'
                            f'<span class="{badge_cls}">{badge_icon} {_esc(res["status"])}</span>'
                            f'</div>'
                            f'<div class="detector-pill">🛰️ Bộ dò: {_esc(det_label)}</div>'
                            f'</div>'
                        )
                        st.markdown(header_html, unsafe_allow_html=True)
                    else:
                        lot = res.get("lot_summary") or {
                            "total": len(per_fruit),
                            "fresh": sum(1 for f in per_fruit if f.get("status") == "Tươi"),
                            "warn": sum(1 for f in per_fruit if f.get("status") == "Cần kiểm tra"),
                            "bad": sum(1 for f in per_fruit if f.get("status") == "Kém tươi"),
                            "avg_freshness": round(
                                sum(float(f.get("freshness_index", 0)) for f in per_fruit) / len(per_fruit), 1
                            ),
                        }
                        lot_html = (
                            f'<div class="lot-overview-box">'
                            f'<div class="res-header-row" style="margin-bottom:8px;">'
                            f'<span style="font-size:16.5px; font-weight:800; color:#3B1D1E;">📦 Tổng quan lô ({_esc(lot["total"])} quả)</span>'
                            f'<span class="{badge_cls}">{badge_icon} Cảnh báo: {_esc(res["status"])}</span>'
                            f'</div>'
                            f'<div class="kpi-grid" style="margin:6px 0 8px 0;">'
                            f'<div class="kpi-mini"><div class="kpi-mini-label">Điểm tươi TB lô</div><div class="kpi-mini-val">{_esc(lot["avg_freshness"])}/100</div></div>'
                            f'<div class="kpi-mini"><div class="kpi-mini-label">Đạt chuẩn Tươi</div><div class="kpi-mini-val" style="color:#166534;">{_esc(lot["fresh"])}/{_esc(lot["total"])}</div></div>'
                            f'<div class="kpi-mini"><div class="kpi-mini-label">Điểm thấp nhất</div><div class="kpi-mini-val">{_esc(res.get("freshness_index", 0))}/100</div></div>'
                            f'</div>'
                            f'<div style="font-size:12.8px; color:#4A2A2C; line-height:1.45;">'
                            f'<b>Loại quả:</b> {_esc(res.get("fruit", ""))} · '
                            f'<b style="color:#166534;">{_esc(lot["fresh"])} Tươi</b> · '
                            f'<b style="color:#92400E;">{_esc(lot["warn"])} Cần kiểm tra</b> · '
                            f'<b style="color:#991B1B;">{_esc(lot["bad"])} Kém tươi</b>'
                            f'</div>'
                            f'<div style="font-size:11.8px; color:#6B3B3E; margin-top:4px;">'
                            f'Nhãn cảnh báo tổng lấy theo quả kém nhất để đảm bảo an toàn thực phẩm.'
                            f'</div>'
                            f'<div class="detector-pill">🛰️ Bộ dò: {_esc(det_label)}</div>'
                            f'</div>'
                        )
                        st.markdown(lot_html, unsafe_allow_html=True)

                    for pf in per_fruit:
                        _, _, crop_b64 = crop_fruit_thumbnail(
                            vis_img, pf.get("bbox_xyxy"), pad=6, max_size=(220, 220), quality=86
                        )
                        st.markdown(
                            _build_fruit_card_html(pf, res, crop_b64, show_culinary=show_culinary),
                            unsafe_allow_html=True,
                        )
                        top3_pf = pf.get("top3") or (res.get("top3") if len(per_fruit) == 1 else [])
                        if top3_pf:
                            fid = pf.get("fruit_id", 1)
                            fname = pf.get("fruit_name", "")
                            with st.expander(f"📊 Top 3 xác suất AI — Q{fid} ({fname})", expanded=False):
                                for label_name, prob_pct in top3_pf:
                                    st.progress(min(max(int(round(prob_pct)), 0), 100), text=f"{label_name}: {prob_pct}%")

                if vis_img is not None:
                    with st.expander(f"🔬 Xem bản đồ phân đoạn & vùng thâm — {det_label}", expanded=True):
                        st.image(
                            vis_img,
                            caption="Viền xanh/cam/đỏ: Ranh giới từng quả (Q1, Q2...) | Khung chữ nhật (nếu có): YOLO | Viền vàng & phủ đỏ: Vết thâm/mốc",
                            use_container_width=True
                        )
            else:
                ready_html = (
                    '<div class="res-card-box" style="min-height: 410px; display:flex; flex-direction:column; justify-content:center;">'
                    '<div style="font-size:18px; font-weight:800; color:#3B1D1E; margin-bottom:10px;">🔍 Sẵn sàng kiểm tra độ tươi</div>'
                    '<p style="font-size:14px; color:#543537; line-height:1.6;">'
                    'Tải ảnh lên hoặc chụp trực tiếp bằng camera ở khung bên trái để hệ thống đánh giá toàn diện độ tươi của hoa quả.'
                    '</p>'
                    '<div class="detail-row"><span>🤖 <b>Nhánh Deep Learning:</b></span><span>EfficientNetV2B0 (TTA 4 góc)</span></div>'
                    '<div class="detail-row"><span>✂️ <b>Nhánh Định vị & Thị giác:</b></span><span>YOLOv8 + GrabCut cục bộ + HSV/LAB + Contour</span></div>'
                    '<div class="detail-row"><span>🍎 <b>Phạm vi nhận diện:</b></span><span>Táo, Chuối, Nho, Xoài, Cam, Dâu tây (1 hoặc nhiều quả)</span></div>'
                    '<div class="note-box-preserve">📸 <b>Mẹo chụp chuẩn:</b> Đặt quả tách nhau nhẹ và đủ ánh sáng để hệ thống định vị và trả thẻ đánh giá riêng cho từng quả (Q1, Q2...).</div>'
                    '</div>'
                )
                st.markdown(ready_html, unsafe_allow_html=True)

    st.markdown(
        '<div class="fruits-watermark-row">'
        '<span class="fruits-big-text">FRUITS</span>'
        '<span class="fruits-apple-deco">🍎</span>'
        '</div>',
        unsafe_allow_html=True
    )


# =========================================================
# TRANG 2: TỔNG QUAN
# =========================================================
def render_overview():
    with st.container(border=True):
        st.markdown('<span class="main-pink-board"></span>', unsafe_allow_html=True)
        st.markdown("### 📊 Tổng quan chất lượng hoa quả")

        history = st.session_state.history
        total = len(history)
        fresh_cnt = sum(1 for item in history if item["is_fresh"])
        fresh_rate = round((fresh_cnt / total) * 100) if total > 0 else 0
        avg_idx = round(sum(item.get("freshness_index", item["confidence"]) for item in history) / total) if total > 0 else 0
        goal = st.session_state.user["weekly_goal"] if st.session_state.user else 14

        c1, c2, c3, c4 = st.columns(4)
        total_fruits_scanned = sum(int(item.get("fruit_count", 0)) for item in history)
        with c1:
            st.markdown(f'<div class="soft-white-card"><b>Tổng lượt quét</b><h2 style="color:#A31D18;margin:4px 0;">{total}</h2><span>{total_fruits_scanned} quả trong {total} ảnh</span></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="soft-white-card"><b>Tỷ lệ đạt tươi</b><h2 style="color:#2E5A27;margin:4px 0;">{fresh_rate}%</h2><span>{fresh_cnt}/{total} mẫu đạt chuẩn</span></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="soft-white-card"><b>Chỉ số tươi TB</b><h2 style="color:#A31D18;margin:4px 0;">{avg_idx}/100</h2><span>Điểm Hybrid AI</span></div>', unsafe_allow_html=True)
        with c4:
            st.markdown(f'<div class="soft-white-card"><b>Mục tiêu tuần</b><h2 style="color:#A31D18;margin:4px 0;">{min(total, goal)}/{goal}</h2><span>Lượt kiểm tra</span></div>', unsafe_allow_html=True)

        if total > 0:
            df = pd.DataFrame(history)
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown('<div class="soft-white-card"><b>Phân bố theo trạng thái</b></div>', unsafe_allow_html=True)
                st.bar_chart(df["status"].value_counts())
            with col_b:
                st.markdown('<div class="soft-white-card"><b>Phân bố theo loại hoa quả</b></div>', unsafe_allow_html=True)
                st.bar_chart(df["fruit"].value_counts())
        else:
            st.markdown(
                '<div class="soft-white-card">'
                '<b>Chưa có dữ liệu thống kê</b><br>'
                'Hãy chuyển sang tab <b>KIỂM TRA</b> và tải lên ảnh hoa quả đầu tiên để xem biểu đồ phân tích tại đây.'
                '</div>',
                unsafe_allow_html=True
            )


# =========================================================
# TRANG 3: LỊCH SỬ
# =========================================================
def render_history():
    with st.container(border=True):
        st.markdown('<span class="main-pink-board"></span>', unsafe_allow_html=True)
        st.markdown("### 🕒 Lịch sử kiểm tra")

        history = st.session_state.history
        if not history:
            st.markdown(
                '<div class="soft-white-card">Chưa có bản ghi nào trong phiên làm việc hiện tại.</div>',
                unsafe_allow_html=True
            )
            return

        f1, f2, f3 = st.columns([1.4, 1, 1])
        with f1:
            status_filter = st.selectbox(
                "Lọc theo trạng thái",
                ["Tất cả", "Tươi", "Cần kiểm tra", "Kém tươi"],
                label_visibility="collapsed"
            )
        with f2:
            export_df = pd.DataFrame(history).drop(columns=["thumb"], errors="ignore")
            if "per_fruit" in export_df.columns:
                export_df["per_fruit"] = export_df["per_fruit"].apply(format_per_fruit_summary)
            if "lot_summary" in export_df.columns:
                export_df["lot_summary"] = export_df["lot_summary"].apply(format_lot_summary)
            csv_data = export_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "📥 Xuất file CSV",
                data=csv_data,
                file_name="fruitcheck_history.csv",
                mime="text/csv",
                use_container_width=True
            )
        with f3:
            if st.button("🗑️ Xóa lịch sử", use_container_width=True):
                st.session_state.history = []
                st.rerun()

        filtered = [
            item for item in history
            if status_filter == "Tất cả" or item["status"] == status_filter
        ]

        for item in filtered:
            _, _, _, badge_bg, badge_fg = _status_meta(item.get("status", ""))
            pf_list = item.get("per_fruit") or []
            pills_html = ""
            if pf_list:
                pills = []
                for pf in pf_list:
                    _, _, _, p_bg, p_fg = _status_meta(pf.get("status", ""))
                    pills.append(
                        f'<span class="history-fruit-pill" style="background:{p_bg}; color:{p_fg};">'
                        f'Q{_esc(pf.get("fruit_id", "?"))}: {_esc(pf.get("fruit_name", ""))} · '
                        f'{_esc(pf.get("status", ""))} {_esc(pf.get("freshness_index", 0))}/100'
                        f'</span>'
                    )
                pills_html = f'<div class="history-fruit-pills">{"".join(pills)}</div>'

            st.markdown(
                f'<div class="soft-white-card" style="display:flex; gap:16px; align-items:center;">'
                f'<img src="data:image/jpeg;base64,{item["thumb"]}" style="width:78px; height:78px; object-fit:cover; border-radius:12px; border:1px solid #E39AA3;" />'
                f'<div style="flex:1; min-width:0;">'
                f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">'
                f'<b style="font-size:15.5px;">{_esc(item["fruit"])} · <span style="background:{badge_bg}; color:{badge_fg}; padding:2px 10px; border-radius:999px; font-size:12.5px;">{_esc(item["status"])} (Chỉ số tươi: {_esc(item.get("freshness_index", item["confidence"]))}/100)</span></b>'
                f'<span style="font-size:12px; color:#7A494C;">{_esc(item["time"])}</span>'
                f'</div>'
                f'{pills_html}'
                f'<div style="font-size:13px; margin-top:6px;">Bảo quản: <b>{_esc(item["preservation"])}</b> · Vùng nâu: <b>{_esc(item.get("brown_ratio", 0))}%</b> · Vùng tối: <b>{_esc(item["dark_ratio"])}%</b></div>'
                f'<div style="font-size:12.5px; color:#5A3335; margin-top:4px;">{_esc(item["advice"])}</div>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True
            )


# =========================================================
# TRANG 4: CẨM NANG BẢO QUẢN
# =========================================================
def render_guide():
    with st.container(border=True):
        st.markdown('<span class="main-pink-board"></span>', unsafe_allow_html=True)
        st.markdown("### 📚 Cẩm nang chọn & bảo quản hoa quả")

        query = st.text_input("Tìm nhanh loại quả (ví dụ: Táo, Chuối, Nho...)", "")
        guides = [
            g for g in FRUIT_GUIDES
            if query.strip().lower() in g["name"].lower()
        ]

        cols = st.columns(2, gap="medium")
        for idx, g in enumerate(guides):
            with cols[idx % 2]:
                st.markdown(
                    f'<div class="soft-white-card">'
                    f'<div style="font-size:18px; font-weight:800; color:#A31D18; margin-bottom:6px;">{g["icon"]} {g["name"]}</div>'
                    f'<div style="font-size:13px; margin-bottom:8px;">❄️ <b>{g["storage_type"]}</b> ({g["temp"]}) · ⏳ <b>{g["duration"]}</b></div>'
                    f'<div style="font-size:13px; margin-bottom:6px;"><b>Cách chọn ngon:</b> {g["pick_tip"]}</div>'
                    f'<div style="font-size:13px;"><b>Mẹo bảo quản:</b> {g["store_tip"]}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )
                if st.button(f"🔍 Kiểm tra {g['name']} ngay", key=f"guide_btn_{g['name']}", use_container_width=True):
                    st.session_state.selected_fruit = f"{g['icon']} {g['name']}"
                    st.session_state.page = "KIỂM TRA"
                    st.rerun()


# =========================================================
# TRANG 5: TÀI KHOẢN
# =========================================================
def render_account():
    with st.container(border=True):
        st.markdown('<span class="main-pink-board"></span>', unsafe_allow_html=True)
        st.markdown("### 👤 Tài khoản & Huy hiệu sống xanh")

        if st.session_state.user:
            u = st.session_state.user
            scans = len(st.session_state.history)
            st.markdown(
                f'<div class="soft-white-card">'
                f'<div style="font-size:20px; font-weight:800; color:#A31D18;">{u["avatar"]} {u["name"]}</div>'
                f'<div style="font-size:13px; color:#6B3B3E; margin-top:4px;">Ngày tham gia: <b>{u["joined"]}</b> · Quả yêu thích: <b>{", ".join(u["favorite_fruits"])}</b></div>'
                f'</div>',
                unsafe_allow_html=True
            )

            new_goal = st.slider("Mục tiêu kiểm tra hoa quả mỗi tuần", 5, 30, u["weekly_goal"])
            u["weekly_goal"] = new_goal

            st.markdown("**Bộ sưu tập huy hiệu**")
            b1, b2, b3, b4 = st.columns(4)
            badges = [
                (b1, "🌱", "Người mới", scans >= 1),
                (b2, "🍎", "Sành chọn quả", scans >= 3),
                (b3, "🥗", "Healthy Lover", scans >= 7),
                (b4, "🏆", "Chuyên gia AI", scans >= 15),
            ]
            for col, icon, title, unlocked in badges:
                cls = "badge-card" if unlocked else "badge-card badge-locked"
                status_txt = "Đã mở khóa" if unlocked else "Chưa đạt"
                with col:
                    st.markdown(f'<div class="{cls}"><div style="font-size:32px;">{icon}</div><b>{title}</b><div style="font-size:11.5px;">{status_txt}</div></div>', unsafe_allow_html=True)

            st.write("")
            if st.button("Đăng xuất", type="secondary"):
                st.session_state.user = None
                st.rerun()
        else:
            t_login, t_reg = st.tabs(["Đăng nhập", "Đăng ký mới"])
            with t_login:
                with st.form("login_form"):
                    email = st.text_input("Email", value="demo@fruitcheck.ai")
                    pwd = st.text_input("Mật khẩu", type="password", value="123")
                    submitted = st.form_submit_button("Đăng nhập ngay", type="primary", use_container_width=True)
                    if submitted:
                        db_user = st.session_state.users_db.get(email.strip().lower())
                        if db_user and db_user["password"] == pwd:
                            st.session_state.user = db_user
                            st.rerun()
                        else:
                            st.error("Email hoặc mật khẩu chưa đúng.")
            with t_reg:
                with st.form("reg_form"):
                    r_name = st.text_input("Tên hiển thị")
                    r_email = st.text_input("Email")
                    r_pwd = st.text_input("Mật khẩu", type="password")
                    r_avatar = st.selectbox("Biểu tượng đại diện", ["🍓", "🍎", "🍇", "🍊", "🥭"])
                    reg_sub = st.form_submit_button("Tạo tài khoản", type="primary", use_container_width=True)
                    if reg_sub:
                        if r_name and r_email and r_pwd:
                            new_user = {
                                "name": r_name.strip(),
                                "password": r_pwd,
                                "avatar": r_avatar,
                                "joined": datetime.now().strftime("%d/%m/%Y"),
                                "weekly_goal": 14,
                                "favorite_fruits": ["Táo", "Chuối"]
                            }
                            st.session_state.users_db[r_email.strip().lower()] = new_user
                            st.session_state.user = new_user
                            st.rerun()
                        else:
                            st.warning("Vui lòng điền đầy đủ thông tin.")


# =========================================================
# TRANG 6: CÀI ĐẶT
# =========================================================
def render_settings():
    with st.container(border=True):
        st.markdown('<span class="main-pink-board"></span>', unsafe_allow_html=True)
        st.markdown("### ⚙️ Cài đặt phân tích & giao diện")

        st.session_state.settings["strict_mode"] = st.toggle(
            "Chế độ đánh giá khắt khe (yêu cầu độ tin cậy ≥ 85% mới xếp loại Tươi)",
            value=st.session_state.settings["strict_mode"]
        )
        st.session_state.settings["auto_save"] = st.toggle(
            "Tự động lưu kết quả vào Lịch sử kiểm tra",
            value=st.session_state.settings["auto_save"]
        )
        st.session_state.settings["show_culinary"] = st.toggle(
            "Hiển thị gợi ý chế biến món ăn phù hợp với độ chín",
            value=st.session_state.settings["show_culinary"]
        )

        if st.button("Khôi phục cài đặt mặc định", type="secondary"):
            st.session_state.settings = {
                "strict_mode": False,
                "auto_save": True,
                "show_culinary": True,
                "language": "Tiếng Việt"
            }
            st.success("Đã đặt lại toàn bộ cài đặt mặc định.")


# =========================================================
# ĐIỀU HƯỚNG TRANG CHÍNH
# =========================================================
page = st.session_state.page
if page == "KIỂM TRA":
    render_scanner()
elif page == "TỔNG QUAN":
    render_overview()
elif page == "LỊCH SỬ":
    render_history()
elif page == "CẨM NANG":
    render_guide()
elif page == "TÀI KHOẢN":
    render_account()
elif page == "CÀI ĐẶT":
    render_settings()


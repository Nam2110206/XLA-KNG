import os
import io
import json
import base64
import hashlib
import urllib.request
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw
from openpyxl.drawing.image import Image as XLImage

st.set_page_config(
    page_title="FruitCheckAI - Healthy Bites",
    page_icon="🍎",
    layout="wide"
)

# =========================================================
# CẤU HÌNH ĐƯỜNG DẪN MODEL & GITHUB RELEASES
# =========================================================
MODEL_DIR = "models"
MODEL_CANDIDATES = [
    os.path.join(MODEL_DIR, "fruit_model_inference.keras"),
    os.path.join(MODEL_DIR, "fruit_efficientnetv2_best.keras"),
]
LABELS_PATH = os.path.join(MODEL_DIR, "class_names.json")

# Nếu bạn lưu file model trên GitHub Releases (repo Public), dán link vào 2 biến dưới.
# Nếu đã đẩy thẳng file vào thư mục models/ bằng git push thì để trống "" là được.
MODEL_URL = "https://github.com/Nam2110206/XLA-KNG/releases/download/v1.0/fruit_model_inference.keras"
LABELS_URL = ""

IMG_SIZE = (224, 224)

# Danh sách 12 nhãn mặc định theo đúng thứ tự chữ cái của dataset1
DEFAULT_CLASS_NAMES = [
    "FreshApple", "FreshBanana", "FreshGrape",
    "FreshMango", "FreshOrange", "FreshStrawberry",
    "RottenApple", "RottenBanana", "RottenGrape",
    "RottenMango", "RottenOrange", "RottenStrawberry",
]

# Ánh xạ tên lớp tiếng Anh -> Tiếng Việt & thông tin tư vấn
FRUIT_META = {
    "Apple": {
        "vi": "🍎 Táo",
        "fresh_preserve": "2 – 4 tuần (ngăn mát 1°C – 4°C)",
        "warn_preserve": "1 – 2 ngày (nên dùng sớm)",
        "rotten_preserve": "Không nên tiếp tục bảo quản",
        "fresh_advice": "Bọc giấy báo hoặc để ngăn rau quả riêng để tránh khí ethylene làm chín nhanh quả khác.",
        "warn_advice": "Kiểm tra kỹ vết thâm nhẹ, gọt bỏ phần mềm trước khi ăn.",
        "rotten_advice": "Quả có dấu hiệu hư hỏng rõ rệt, nên loại bỏ để tránh lây mốc sang quả lành.",
        "fresh_culinary": "Ăn tươi, làm salad táo, nước ép táo hoặc táo nướng quế.",
        "warn_culinary": "Gọt vỏ nấu sốt táo, mứt táo hoặc làm bánh táo nướng.",
        "rotten_culinary": "Không khuyến nghị chế biến thực phẩm.",
    },
    "Banana": {
        "vi": "🍌 Chuối",
        "fresh_preserve": "3 – 5 ngày (nhiệt độ phòng 18°C – 22°C)",
        "warn_preserve": "1 – 2 ngày (chín kỹ)",
        "rotten_preserve": "Không nên tiếp tục bảo quản",
        "fresh_advice": "Bọc màng bọc thực phẩm quanh đầu cuống nải chuối để làm chậm quá trình thâm vỏ.",
        "warn_advice": "Nên dùng trong ngày hoặc bóc vỏ cấp đông để làm sinh tố.",
        "rotten_advice": "Quả có dấu hiệu dập nát hoặc lên men, không nên ăn sống.",
        "fresh_culinary": "Ăn trực tiếp, trộn yến mạch, làm sinh tố chuối sữa chua.",
        "warn_culinary": "Rất hợp làm bánh chuối nướng (banana bread), kem chuối hoặc sinh tố.",
        "rotten_culinary": "Không khuyến nghị sử dụng nếu thịt quả đã chảy nước/có mùi chua.",
    },
    "Grape": {
        "vi": "🍇 Nho",
        "fresh_preserve": "5 – 7 ngày (ngăn mát 0°C – 4°C)",
        "warn_preserve": "1 – 2 ngày (lọc bỏ quả mềm)",
        "rotten_preserve": "Không nên tiếp tục bảo quản",
        "fresh_advice": "Không rửa trước khi cất tủ lạnh; giữ nguyên chùm trong hộp thoáng khí có lót giấy thấm.",
        "warn_advice": "Tách bỏ ngay các quả nhũn hoặc nứt vỏ để tránh lan sang cả chùm.",
        "rotten_advice": "Nho dễ sinh mốc trắng và lên men nhanh, nên loại bỏ phần hỏng.",
        "fresh_culinary": "Rửa sạch ăn tươi, trộn salad trái cây hoặc cấp đông ăn như kẹo lạnh.",
        "warn_culinary": "Chọn các quả còn nguyên vẹn để ép nước hoặc nấu siro nho.",
        "rotten_culinary": "Không khuyến nghị chế biến thực phẩm.",
    },
    "Mango": {
        "vi": "🥭 Xoài",
        "fresh_preserve": "4 – 6 ngày (nhiệt độ phòng đến khi chín, sau đó ngăn mát)",
        "warn_preserve": "1 – 2 ngày trong ngăn mát",
        "rotten_preserve": "Không nên tiếp tục bảo quản",
        "fresh_advice": "Để nơi thoáng mát cho chín tự nhiên, khi chín mềm mới chuyển vào ngăn mát tủ lạnh.",
        "warn_advice": "Xoài chín kỹ dễ thâm đầu cuống, nên cắt ăn sớm hoặc cấp đông.",
        "rotten_advice": "Vỏ có vùng thâm đen/nhũn lớn, tránh sử dụng phần thịt bị úng hoặc có mùi lạ.",
        "fresh_culinary": "Ăn tươi, làm xoài dầm, xôi xoài hoặc gỏi xoài.",
        "warn_culinary": "Xay sinh tố xoài, làm kem xoài hoặc chè xoài.",
        "rotten_culinary": "Không khuyến nghị chế biến thực phẩm.",
    },
    "Orange": {
        "vi": "🍊 Cam / Quýt",
        "fresh_preserve": "1 – 2 tuần (ngăn mát 4°C – 7°C)",
        "warn_preserve": "2 – 3 ngày",
        "rotten_preserve": "Không nên tiếp tục bảo quản",
        "fresh_advice": "Đặt trong túi lưới hoặc khay thoáng khí ở ngăn mát, tránh bọc túi nilon kín gây đọng nước.",
        "warn_advice": "Vỏ bắt đầu khô hoặc có đốm nhẹ, ưu tiên vắt nước dùng sớm.",
        "rotten_advice": "Cam hỏng rất nhanh phát sinh mốc xanh/trắng, cần cách ly và loại bỏ ngay.",
        "fresh_culinary": "Vắt nước cam tươi, ăn múi trực tiếp hoặc làm salad cam.",
        "warn_culinary": "Vắt nước uống ngay nếu ruột bên trong vẫn còn thơm và không đắng.",
        "rotten_culinary": "Không khuyến nghị chế biến thực phẩm.",
    },
    "Strawberry": {
        "vi": "🍓 Dâu tây",
        "fresh_preserve": "3 – 5 ngày (ngăn mát 2°C – 4°C)",
        "warn_preserve": "Trong ngày (cần dùng ngay)",
        "rotten_preserve": "Không nên tiếp tục bảo quản",
        "fresh_advice": "Không rửa trước khi cất; xếp 1 lớp trong hộp kín có lót khăn giấy khô hút ẩm.",
        "warn_advice": "Lọc bỏ quả dập nhũn ở đáy hộp và rửa ăn ngay phần còn tươi.",
        "rotten_advice": "Dâu tây bị nhũn hoặc mốc trắng lan rất nhanh, nên bỏ để đảm bảo an toàn.",
        "fresh_culinary": "Ăn tươi, trộn sữa chua Hy Lạp, trang trí bánh hoặc làm sinh tố.",
        "warn_culinary": "Cắt bỏ chỗ dập nhẹ, sên mứt dâu hoặc nấu siro dâu.",
        "rotten_culinary": "Không khuyến nghị chế biến thực phẩm.",
    },
}

UI_TO_EN_FRUIT = {meta["vi"]: en for en, meta in FRUIT_META.items()}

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
# DỮ LIỆU CẨM NANG HOA QUẢ (KHỚP 6 LOẠI QUẢ CỦA DATASET1)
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
        "pick_tip": "Chọn chùm cuống còn xanh, quả căng mọng có lớp phấn trắng tự nhiên phủ đều, không bị rụng cuống.",
        "store_tip": "Không rửa trước khi cất tủ lạnh; bảo quản nguyên chùm trong hộp có lót khăn giấy hút ẩm."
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
# LÕI AI: NẠP MODEL EFFICIENTNETV2B0 & PHÂN TÍCH ẢNH (TTA 4 GÓC)
# =========================================================
def download_if_missing(url: str, save_path: str):
    if url and not os.path.exists(save_path):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        urllib.request.urlretrieve(url, save_path)


@st.cache_resource(show_spinner="Đang tải mô hình AI EfficientNetV2B0...")
def get_cached_model():
    # 1. Tìm file model cục bộ trong thư mục models/
    model_path = next((p for p in MODEL_CANDIDATES if os.path.exists(p)), None)

    # 2. Nếu chưa có cục bộ nhưng có khai báo link GitHub Releases -> tự động tải về
    if model_path is None and MODEL_URL:
        target_path = MODEL_CANDIDATES[0]
        download_if_missing(MODEL_URL, target_path)
        model_path = target_path

    if model_path is None or not os.path.exists(model_path):
        raise FileNotFoundError(
            "Không tìm thấy file model trong thư mục `models/` "
            "(`fruit_model_inference.keras` hoặc `fruit_efficientnetv2_best.keras`). "
            "Hãy đẩy file model vào thư mục `models/` hoặc điền link vào `MODEL_URL` ở đầu file `app.py`."
        )

    # 3. Nạp danh sách nhãn class_names.json
    if not os.path.exists(LABELS_PATH) and LABELS_URL:
        download_if_missing(LABELS_URL, LABELS_PATH)

    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH, "r", encoding="utf-8") as f:
            class_names = json.load(f)
    else:
        class_names = DEFAULT_CLASS_NAMES

    model = tf.keras.models.load_model(model_path, compile=False)
    return model, class_names


def parse_class_label(label: str):
    low = label.lower()
    if low.startswith("fresh"):
        return "Fresh", label[5:]
    if low.startswith("rotten"):
        return "Rotten", label[6:]
    return "Other", label


def analyze_surface_pil(image: Image.Image):
    """Phân tích màu sắc, vùng nâu/thâm và tạo ảnh trực quan bằng PIL + NumPy (không cần OpenCV)."""
    img_224 = image.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    rgb = np.array(img_224, dtype=np.uint8)
    hsv = np.array(img_224.convert("HSV"), dtype=np.uint8)

    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Tách nền sáng đơn giản (nếu nền quá ít hoặc đồng màu thì lấy toàn bộ khung ảnh)
    fg_mask = ~((s < 28) & (v > 225))
    fg_pixels = int(fg_mask.sum())
    if fg_pixels < 0.08 * (IMG_SIZE[0] * IMG_SIZE[1]):
        fg_mask = np.ones((IMG_SIZE[0], IMG_SIZE[1]), dtype=bool)
        fg_pixels = int(fg_mask.sum())

    # Vùng tối (Kênh V thấp) và vùng nâu/thâm (Kênh H trong dải nâu-vàng đậm)
    dark_mask = fg_mask & (v < 65)
    brown_mask = fg_mask & (h >= 6) & (h <= 32) & (s >= 45) & (v >= 45) & (v <= 155)
    defect_mask = dark_mask | brown_mask

    dark_ratio = round(float(dark_mask.sum()) / fg_pixels * 100.0, 1)
    brown_ratio = round(float(brown_mask.sum()) / fg_pixels * 100.0, 1)

    # Điểm bề mặt vỏ (0 - 100)
    surface_score = int(np.clip(round(100 - brown_ratio * 1.15 - dark_ratio * 0.95), 5, 100))

    # Tạo ảnh trực quan: phủ lớp đỏ mờ lên vùng nghi ngờ thâm/tối + vẽ khung bao vật thể
    overlay = rgb.copy().astype(np.float32)
    red_tint = np.array([230.0, 45.0, 45.0], dtype=np.float32)
    overlay[defect_mask] = 0.55 * overlay[defect_mask] + 0.45 * red_tint
    vis_img = Image.fromarray(overlay.astype(np.uint8))

    ys, xs = np.where(fg_mask)
    if len(xs) > 0 and len(ys) > 0:
        draw = ImageDraw.Draw(vis_img)
        draw.rectangle([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], outline=(46, 204, 113), width=3)

    # Đánh giá mô tả màu sắc theo độ bão hòa trung bình của vật thể
    mean_sat = float(s[fg_mask].mean())
    if mean_sat >= 115:
        color_desc = "Màu sắc tươi sáng, độ bão hòa tốt"
    elif mean_sat >= 70:
        color_desc = "Màu sắc trung tính, ở mức khá"
    else:
        color_desc = "Màu hơi xỉn hoặc thiếu sáng"

    if surface_score >= 82:
        surface_desc = "Bề mặt mịn, ít vết thâm/đốm tối"
    elif surface_score >= 60:
        surface_desc = "Có một vài đốm sậm màu nhẹ trên vỏ"
    else:
        surface_desc = "Nhiều vùng thâm nâu hoặc mảng tối đáng chú ý"

    return {
        "surface_score": surface_score,
        "brown_ratio": brown_ratio,
        "dark_ratio": dark_ratio,
        "color_desc": color_desc,
        "surface_desc": surface_desc,
        "visual_analysis": vis_img,
    }


def run_analysis(image: Image.Image, fruit_type: str = "Tự động nhận diện", strict: bool = False):
    model, class_names = get_cached_model()

    # Giữ nguyên pixel [0, 255] vì EfficientNetV2B0 đã tích hợp include_preprocessing=True
    img_224 = image.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.array(img_224, dtype=np.float32)

    # TTA 4 góc lật giúp tăng độ ổn định và độ chính xác
    batch = np.stack([
        arr,
        np.fliplr(arr),
        np.flipud(arr),
        np.fliplr(np.flipud(arr)),
    ], axis=0)

    probs = np.mean(model.predict(batch, verbose=0), axis=0)

    # Lấy Top 3 dự đoán gốc của AI
    top3_idx = np.argsort(probs)[::-1][:3]
    top3 = [(class_names[int(i)], round(float(probs[int(i)]) * 100.0, 1)) for i in top3_idx]

    # Nếu người dùng chọn thủ công loại quả -> tập trung so sánh đúng cặp Fresh/Rotten của quả đó
    manual_en = UI_TO_EN_FRUIT.get(fruit_type)
    if manual_en:
        idx_f = next((i for i, c in enumerate(class_names) if c.lower() == f"fresh{manual_en.lower()}"), None)
        idx_r = next((i for i, c in enumerate(class_names) if c.lower() == f"rotten{manual_en.lower()}"), None)
        if idx_f is not None and idx_r is not None:
            pf = float(probs[idx_f])
            pr = float(probs[idx_r])
            pair_sum = pf + pr + 1e-8
            is_fresh_pred = pf >= pr
            status_raw = "Fresh" if is_fresh_pred else "Rotten"
            fruit_en = manual_en
            confidence = round(max(pf, pr) / pair_sum * 100.0, 1)
            ai_fresh_score = (pf / pair_sum) * 100.0
        else:
            top_idx = int(np.argmax(probs))
            status_raw, fruit_en = parse_class_label(class_names[top_idx])
            confidence = round(float(probs[top_idx]) * 100.0, 1)
            ai_fresh_score = confidence if status_raw == "Fresh" else (100.0 - confidence)
    else:
        top_idx = int(np.argmax(probs))
        status_raw, fruit_en = parse_class_label(class_names[top_idx])
        confidence = round(float(probs[top_idx]) * 100.0, 1)

        # Tính xác suất tươi riêng cho đúng loại quả nhận diện được
        idx_f = next((i for i, c in enumerate(class_names) if c.lower() == f"fresh{fruit_en.lower()}"), None)
        idx_r = next((i for i, c in enumerate(class_names) if c.lower() == f"rotten{fruit_en.lower()}"), None)
        if idx_f is not None and idx_r is not None:
            pf, pr = float(probs[idx_f]), float(probs[idx_r])
            ai_fresh_score = (pf / (pf + pr + 1e-8)) * 100.0
        else:
            ai_fresh_score = confidence if status_raw == "Fresh" else (100.0 - confidence)

    surf = analyze_surface_pil(image)

    # Tổng hợp chỉ số tươi (85% từ EfficientNetV2B0 + 15% từ phân tích bề mặt)
    freshness_index = int(np.clip(round(0.85 * ai_fresh_score + 0.15 * surf["surface_score"]), 1, 100))

    # Xếp loại trạng thái
    conf_req = 85.0 if strict else 65.0
    idx_req = 78 if strict else 60

    if status_raw == "Other":
        status = "Cần kiểm tra"
        is_fresh = False
    elif confidence < 50.0:
        status = "Cần kiểm tra"
        is_fresh = False
    elif status_raw == "Fresh" and confidence >= conf_req and freshness_index >= idx_req:
        status = "Tươi"
        is_fresh = True
    elif status_raw == "Fresh" or freshness_index >= 48:
        status = "Cần kiểm tra"
        is_fresh = False
    else:
        status = "Kém tươi"
        is_fresh = False

    meta = FRUIT_META.get(fruit_en)
    if meta:
        fruit_vi = meta["vi"]
        if status == "Tươi":
            preservation = meta["fresh_preserve"]
            advice = meta["fresh_advice"]
            culinary = meta["fresh_culinary"]
        elif status == "Cần kiểm tra":
            preservation = meta["warn_preserve"]
            advice = meta["warn_advice"]
            culinary = meta["warn_culinary"]
        else:
            preservation = meta["rotten_preserve"]
            advice = meta["rotten_advice"]
            culinary = meta["rotten_culinary"]
    else:
        fruit_vi = f"❓ {fruit_en} (Ngoài 6 loại quả)"
        preservation = "Không xác định"
        advice = "Ảnh có thể không thuộc 6 loại quả mô hình đã học (Táo, Chuối, Nho, Xoài, Cam, Dâu tây)."
        culinary = "Vui lòng chụp rõ quả trong khung hình và thử lại."

    return {
        "fruit": fruit_vi,
        "status": status,
        "is_fresh": is_fresh,
        "freshness_index": freshness_index,
        "confidence": confidence,
        "surface_score": surf["surface_score"],
        "brown_ratio": surf["brown_ratio"],
        "dark_ratio": surf["dark_ratio"],
        "color": surf["color_desc"],
        "surface": surf["surface_desc"],
        "preservation": preservation,
        "advice": advice,
        "culinary": culinary,
        "top3": top3,
        "visual_analysis": surf["visual_analysis"],
    }


# =========================================================
# HÀM HỖ TRỢ ẢNH & XUẤT EXCEL CÓ NHÚNG ẢNH
# =========================================================
def image_to_base64(img: Image.Image) -> str:
    thumb = img.copy()
    thumb.thumbnail((110, 110))
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def convert_batch_to_excel(df_results: pd.DataFrame, thumbnails: list = None) -> bytes:
    """Chuyển DataFrame kết quả sang Excel (.xlsx) và nhúng trực tiếp ảnh vào cột C."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_results.to_excel(writer, index=False, sheet_name="Ket_qua_chi_tiet")

        summary_data = {
            "Chỉ tiêu": [
                "Tổng số ảnh đã kiểm tra",
                "Số mẫu Tươi",
                "Số mẫu Cần kiểm tra",
                "Số mẫu Kém tươi",
                "Chỉ số tươi trung bình",
                "Thời gian xuất báo cáo",
            ],
            "Giá trị": [
                len(df_results),
                int((df_results["Trạng thái"] == "Tươi").sum()),
                int((df_results["Trạng thái"] == "Cần kiểm tra").sum()),
                int((df_results["Trạng thái"] == "Kém tươi").sum()),
                f"{round(df_results['Chỉ số tươi (/100)'].mean(), 1)}/100" if len(df_results) > 0 else "0/100",
                datetime.now().strftime("%H:%M:%S %d/%m/%Y"),
            ],
        }
        pd.DataFrame(summary_data).to_excel(writer, index=False, sheet_name="Tong_hop")

        for sheet_name in writer.sheets:
            worksheet = writer.sheets[sheet_name]
            for col in worksheet.columns:
                max_len = 0
                col_letter = col[0].column_letter
                for cell in col:
                    val_str = str(cell.value or "")
                    max_len = max(max_len, len(val_str))
                worksheet.column_dimensions[col_letter].width = min(max_len + 4, 48)

        ws_detail = writer.sheets["Ket_qua_chi_tiet"]
        ws_detail.column_dimensions["C"].width = 16

        if thumbnails:
            for idx, img_bytes in enumerate(thumbnails, start=2):
                if img_bytes:
                    ws_detail.row_dimensions[idx].height = 68
                    xl_img = XLImage(io.BytesIO(img_bytes))
                    xl_img.width = 80
                    xl_img.height = 80
                    ws_detail.add_image(xl_img, f"C{idx}")

    return output.getvalue()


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

        # Thanh chọn 3 chế độ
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
                    "Hệ thống sẽ phân tích toàn bộ lô bằng EfficientNetV2B0 và xuất báo cáo Excel kèm hình ảnh từng mẫu."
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

                            thumb_pil = img.copy()
                            thumb_pil.thumbnail((90, 90))
                            buf_thumb = io.BytesIO()
                            thumb_pil.save(buf_thumb, format="JPEG", quality=85)
                            thumb_bytes = buf_thumb.getvalue()
                            thumb_b64 = base64.b64encode(thumb_bytes).decode()

                            batch_rows.append({
                                "STT": idx,
                                "Tên file ảnh": f.name,
                                "Ảnh mẫu": "",  # Cột C trong Excel dùng để nhúng ảnh
                                "Loại quả nhận diện": res["fruit"],
                                "Trạng thái": res["status"],
                                "Chỉ số tươi (/100)": res["freshness_index"],
                                "Độ tin cậy AI (%)": res["confidence"],
                                "Điểm bề mặt (/100)": res["surface_score"],
                                "Tỷ lệ đốm nâu (%)": res["brown_ratio"],
                                "Tỷ lệ vùng tối (%)": res["dark_ratio"],
                                "Thời gian bảo quản": res["preservation"],
                                "Khuyến nghị": res["advice"],
                                "Gợi ý chế biến": res["culinary"],
                                "_img_bytes": thumb_bytes,
                                "_preview_uri": f"data:image/jpeg;base64,{thumb_b64}",
                            })

                            if st.session_state.settings["auto_save"]:
                                history_item = {
                                    k: v for k, v in res.items()
                                    if k not in ("visual_analysis", "top3")
                                }
                                st.session_state.history.insert(0, {
                                    "time": datetime.now().strftime("%H:%M · %d/%m/%Y"),
                                    "thumb": thumb_b64,
                                    **history_item
                                })
                        except Exception as e:
                            batch_rows.append({
                                "STT": idx,
                                "Tên file ảnh": f.name,
                                "Ảnh mẫu": "",
                                "Loại quả nhận diện": "Lỗi đọc ảnh",
                                "Trạng thái": "Lỗi",
                                "Chỉ số tươi (/100)": 0,
                                "Độ tin cậy AI (%)": 0,
                                "Điểm bề mặt (/100)": 0,
                                "Tỷ lệ đốm nâu (%)": 0.0,
                                "Tỷ lệ vùng tối (%)": 0.0,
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

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Tổng ảnh", len(df_for_web))
                k2.metric("✅ Tươi", int((df_for_web["Trạng thái"] == "Tươi").sum()))
                k3.metric("⚠️ Cần kiểm tra", int((df_for_web["Trạng thái"] == "Cần kiểm tra").sum()))
                k4.metric("🚨 Kém tươi", int((df_for_web["Trạng thái"] == "Kém tươi").sum()))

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
        # CHẾ ĐỘ 2: ĐƠN ẢNH / CAMERA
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
                        with st.spinner("Đang nhận diện & đánh giá độ tươi bằng EfficientNetV2B0 (TTA 4 góc)..."):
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
                if res["status"] == "Tươi":
                    badge_cls = "status-badge-fresh"
                    badge_icon = "✅"
                elif res["status"] == "Cần kiểm tra":
                    badge_cls = "status-badge-warn"
                    badge_icon = "⚠️"
                else:
                    badge_cls = "status-badge-bad"
                    badge_icon = "🚨"

                culinary_block = ""
                if st.session_state.settings.get("show_culinary", True):
                    culinary_block = (
                        f'<div class="note-box-culinary">'
                        f'🍽️ <b>Gợi ý chế biến:</b> {res["culinary"]}'
                        f'</div>'
                    )

                card_html = (
                    f'<div class="res-card-box">'
                    f'<div class="res-header-row">'
                    f'<span style="font-size:17px; font-weight:800; color:#3B1D1E;">🔍 Báo cáo phân tích AI</span>'
                    f'<span class="{badge_cls}">{badge_icon} {res["status"]}</span>'
                    f'</div>'
                    f'<div class="kpi-grid">'
                    f'<div class="kpi-mini"><div class="kpi-mini-label">Chỉ số tươi tổng hợp</div><div class="kpi-mini-val">{res["freshness_index"]}/100</div></div>'
                    f'<div class="kpi-mini"><div class="kpi-mini-label">Độ tin cậy AI</div><div class="kpi-mini-val">{res["confidence"]}%</div></div>'
                    f'<div class="kpi-mini"><div class="kpi-mini-label">Điểm bề mặt vỏ</div><div class="kpi-mini-val">{res["surface_score"]}/100</div></div>'
                    f'</div>'
                    f'<div class="detail-row"><span>🍓 <b>Loại quả nhận diện:</b></span><span><b>{res["fruit"]}</b></span></div>'
                    f'<div class="detail-row"><span>🎨 <b>Đánh giá màu sắc:</b></span><span>{res["color"]}</span></div>'
                    f'<div class="detail-row"><span>✨ <b>Tình trạng bề mặt:</b></span><span>{res["surface"]}</span></div>'
                    f'<div class="detail-row"><span>🟤 <b>Tỷ lệ đốm nâu/thâm (HSV):</b></span><span><b>{res["brown_ratio"]}%</b> diện tích quả</span></div>'
                    f'<div class="detail-row"><span>🌑 <b>Tỷ lệ vùng tối (Kênh V):</b></span><span><b>{res["dark_ratio"]}%</b> diện tích quả</span></div>'
                    f'<div class="detail-row"><span>❄️ <b>Thời gian bảo quản:</b></span><span style="color:#A31D18; font-weight:700;">{res["preservation"]}</span></div>'
                    f'<div class="note-box-preserve">💡 <b>Khuyến nghị bảo quản:</b> {res["advice"]}</div>'
                    f'{culinary_block}'
                    f'</div>'
                )
                st.markdown(card_html, unsafe_allow_html=True)

                if res.get("top3"):
                    with st.expander("📊 Xem Top 3 xác suất dự đoán của mô hình AI", expanded=False):
                        for label_name, prob_pct in res["top3"]:
                            st.progress(min(int(round(prob_pct)), 100), text=f"{label_name}: {prob_pct}%")

                if res.get("visual_analysis") is not None:
                    with st.expander("🔬 Xem bản đồ tách vùng & điểm thâm bề mặt", expanded=True):
                        st.image(
                            res["visual_analysis"],
                            caption="Khung xanh: Vùng vật thể | Vùng phủ đỏ: Khu vực có sắc nâu/tối nghi ngờ",
                            use_container_width=True
                        )
            else:
                ready_html = (
                    '<div class="res-card-box" style="min-height: 410px; display:flex; flex-direction:column; justify-content:center;">'
                    '<div style="font-size:18px; font-weight:800; color:#3B1D1E; margin-bottom:10px;">🔍 Sẵn sàng kiểm tra độ tươi</div>'
                    '<p style="font-size:14px; color:#543537; line-height:1.6;">'
                    'Tải ảnh lên hoặc chụp trực tiếp bằng camera ở khung bên trái để hệ thống nhận diện loại quả và đánh giá độ tươi.'
                    '</p>'
                    '<div class="detail-row"><span>🤖 <b>Nhánh Deep Learning:</b></span><span>EfficientNetV2B0 (TTA 4 góc)</span></div>'
                    '<div class="detail-row"><span>🍎 <b>Phạm vi nhận diện:</b></span><span>Táo, Chuối, Nho, Xoài, Cam, Dâu tây</span></div>'
                    '<div class="detail-row"><span>📊 <b>Chỉ số đầu ra:</b></span><span>Điểm tươi tổng hợp, vùng thâm, bảo quản</span></div>'
                    '<div class="note-box-preserve">📸 <b>Mẹo chụp chuẩn:</b> Đặt quả ở giữa khung hình, ánh sáng tự nhiên đều để AI đánh giá chính xác nhất.</div>'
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
        with c1:
            st.markdown(f'<div class="soft-white-card"><b>Tổng lượt quét</b><h2 style="color:#A31D18;margin:4px 0;">{total}</h2><span>Mẫu đã kiểm tra</span></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="soft-white-card"><b>Tỷ lệ đạt tươi</b><h2 style="color:#2E5A27;margin:4px 0;">{fresh_rate}%</h2><span>{fresh_cnt}/{total} mẫu đạt chuẩn</span></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="soft-white-card"><b>Chỉ số tươi TB</b><h2 style="color:#A31D18;margin:4px 0;">{avg_idx}/100</h2><span>Điểm AI tổng hợp</span></div>', unsafe_allow_html=True)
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
            badge_bg = "#DCE5D5" if item["is_fresh"] else "#FBE2D5"
            badge_fg = "#2E5A27" if item["is_fresh"] else "#9C3D18"
            st.markdown(
                f'<div class="soft-white-card" style="display:flex; gap:16px; align-items:center;">'
                f'<img src="data:image/jpeg;base64,{item["thumb"]}" style="width:78px; height:78px; object-fit:cover; border-radius:12px; border:1px solid #E39AA3;" />'
                f'<div style="flex:1;">'
                f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">'
                f'<b style="font-size:15.5px;">{item["fruit"]} · <span style="background:{badge_bg}; color:{badge_fg}; padding:2px 10px; border-radius:999px; font-size:12.5px;">{item["status"]} (Chỉ số tươi: {item.get("freshness_index", item["confidence"])}/100)</span></b>'
                f'<span style="font-size:12px; color:#7A494C;">{item["time"]}</span>'
                f'</div>'
                f'<div style="font-size:13px; margin-top:6px;">Bảo quản: <b>{item["preservation"]}</b> · Vùng nâu: <b>{item.get("brown_ratio", 0)}%</b> · Vùng tối: <b>{item["dark_ratio"]}%</b></div>'
                f'<div style="font-size:12.5px; color:#5A3335; margin-top:4px;">{item["advice"]}</div>'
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

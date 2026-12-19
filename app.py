import io
import pandas as pd
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

st.set_page_config(
    page_title="Класифікація та детекція — YOLO11n",
    page_icon="🧠",
    layout="wide",
)

MODEL_NAME = "YOLO11n (Ultralytics)"

# Переклад найпоширеніших класів COCO українською
UK_LABELS = {
    "person": "людина",
    "bicycle": "велосипед",
    "car": "автомобіль",
    "motorcycle": "мотоцикл",
    "airplane": "літак",
    "bus": "автобус",
    "train": "поїзд",
    "truck": "вантажівка",
    "boat": "човен",
    "traffic light": "світлофор",
    "fire hydrant": "пожежний гідрант",
    "stop sign": "знак стоп",
    "bench": "лавка",
    "bird": "птах",
    "cat": "кіт",
    "dog": "собака",
    "horse": "кінь",
    "sheep": "вівця",
    "cow": "корова",
    "elephant": "слон",
    "bear": "ведмідь",
    "zebra": "зебра",
    "giraffe": "жирафа",
    "backpack": "рюкзак",
    "umbrella": "парасолька",
    "handbag": "сумка",
    "tie": "краватка",
    "suitcase": "валіза",
    "sports ball": "спортивний м’яч",
    "bottle": "пляшка",
    "wine glass": "келих",
    "cup": "чашка",
    "fork": "виделка",
    "knife": "ніж",
    "spoon": "ложка",
    "bowl": "миска",
    "banana": "банан",
    "apple": "яблуко",
    "sandwich": "сендвіч",
    "orange": "апельсин",
    "broccoli": "броколі",
    "carrot": "морква",
    "pizza": "піца",
    "donut": "пончик",
    "cake": "торт",
    "chair": "стілець",
    "couch": "диван",
    "potted plant": "вазон",
    "bed": "ліжко",
    "dining table": "обідній стіл",
    "toilet": "унітаз",
    "tv": "телевізор",
    "laptop": "ноутбук",
    "mouse": "комп’ютерна миша",
    "remote": "пульт",
    "keyboard": "клавіатура",
    "cell phone": "смартфон",
    "microwave": "мікрохвильовка",
    "oven": "духовка",
    "toaster": "тостер",
    "sink": "раковина",
    "refrigerator": "холодильник",
    "book": "книга",
    "clock": "годинник",
    "vase": "ваза",
    "scissors": "ножиці",
    "teddy bear": "плюшевий ведмедик",
    "toothbrush": "зубна щітка",
}


@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")


def translate_label(name: str) -> str:
    return UK_LABELS.get(name.lower(), name)


st.title("Детекція та розпізнавання об’єктів")
st.caption(f"Активна модель: **{MODEL_NAME}** | Класи COCO з українською локалізацією")

with st.sidebar:
    st.header("Налаштування")
    st.info(f"**Модель:** {MODEL_NAME}")
    conf_threshold = st.slider(
        "Поріг упевненості (confidence)",
        min_value=0.05,
        max_value=0.95,
        value=0.35,
        step=0.05,
    )
    top_k = st.slider(
        "Максимум результатів у списку (top-k)",
        min_value=1,
        max_value=20,
        value=10,
    )
    show_boxes = st.checkbox("Показувати рамки на зображенні", value=True)
    show_labels = st.checkbox("Показувати підписи на рамках", value=True)

uploaded_file = st.file_uploader(
    "Завантажте зображення (JPG, JPEG, PNG, WEBP)",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is None:
    st.info("Завантажте фотографію, щоб запустити розпізнавання об’єктів.")
    st.stop()

try:
    image = Image.open(uploaded_file)
    image.verify()
    uploaded_file.seek(0)
    image = Image.open(uploaded_file).convert("RGB")
except (UnidentifiedImageError, OSError, Exception):
    st.error(
        "Не вдалося відкрити файл. Переконайтеся, що це коректне та непошкоджене зображення."
    )
    st.stop()

try:
    with st.spinner("Завантаження моделі та аналіз зображення..."):
        model = load_model()
        results = model.predict(
            source=image,
            conf=conf_threshold,
            verbose=False,
        )
except Exception as err:
    st.error(f"Сталася помилка під час роботи моделі: {err}")
    st.stop()

result = results[0]
boxes = result.boxes

col1, col2 = st.columns(2)
with col1:
    st.subheader("Оригінал")
    st.image(image, use_container_width=True)

with col2:
    st.subheader("Результат розпізнавання")
    if show_boxes and len(boxes) > 0:
        plotted_bgr = result.plot(labels=show_labels)
        plotted_rgb = plotted_bgr[:, :, ::-1]
        st.image(plotted_rgb, use_container_width=True)

        output_img = Image.fromarray(plotted_rgb)
        buf = io.BytesIO()
        output_img.save(buf, format="PNG")
        st.download_button(
            label="Завантажити результат (PNG)",
            data=buf.getvalue(),
            file_name="yolo_result.png",
            mime="image/png",
        )
    else:
        st.image(image, use_container_width=True)
        if len(boxes) == 0:
            st.warning("За заданим порогом упевненості об’єкти не знайдені.")

st.divider()
st.subheader("Знайдені об’єкти")

if len(boxes) == 0:
    st.write("Спробуйте знизити поріг упевненості на бічній панелі.")
else:
    detections = []
    for box in boxes:
        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        raw_name = model.names[cls_id]
        detections.append(
            {
                "Клас (укр.)": translate_label(raw_name),
                "Клас (orig.)": raw_name,
                "Упевненість": conf,
            }
        )

    detections = sorted(detections, key=lambda x: x["Упевненість"], reverse=True)[:top_k]

    for item in detections:
        pct = item["Упевненість"] * 100
        st.write(f"**{item['Клас (укр.)']}** (`{item['Клас (orig.)']}`) — **{pct:.1f}%**")
        st.progress(min(max(item["Упевненість"], 0.0), 1.0))

    st.subheader("Зведена таблиця")
    df = pd.DataFrame(detections)
    df["Упевненість (%)"] = (df["Упевненість"] * 100).round(2)
    st.dataframe(df[["Клас (укр.)", "Клас (orig.)", "Упевненість (%)"]], use_container_width=True)

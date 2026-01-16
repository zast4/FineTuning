"""
Streamlit версия веб-приложения для классификации одежды
"""

import streamlit as st
import numpy as np
from PIL import Image
import onnxruntime as ort
import plotly.graph_objects as go
from pathlib import Path
import time

st.set_page_config(
    page_title="Классификатор одежды",
    page_icon="👕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Конфигурация
MODEL_PATH = "../experiments/checkpoints/model.onnx"
IMAGE_SIZE = (224, 224)

# Значения нормализации ImageNet
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Названия классов с эмодзи
CLASS_NAMES = ['штаны', 'кроссовки', 'футболка']
CLASS_EMOJIS = {'штаны': '👖', 'кроссовки': '👟', 'футболка': '👕'}

# Загрузка модели
@st.cache_resource
def load_model():
    """Загрузка ONNX модели (кэшированная)."""
    ort_session = ort.InferenceSession(MODEL_PATH)
    return ort_session

def preprocess_image(image):
    """Предобработка изображения для входа модели."""
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    image = image.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
    img_array = np.array(image, dtype=np.float32) / 255.0
    img_array = (img_array - MEAN) / STD
    img_array = img_array.transpose(2, 0, 1)
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array.astype(np.float32)

def classify_image(image, ort_session):
    """Классифицировать загруженное изображение."""
    input_name = ort_session.get_inputs()[0].name
    output_name = ort_session.get_outputs()[0].name
    
    processed_image = preprocess_image(image)
    
    # Измерение времени инференса
    start_time = time.time()
    outputs = ort_session.run([output_name], {input_name: processed_image})
    inference_time = (time.time() - start_time) * 1000  # Преобразование в мс
    
    logits = outputs[0][0]
    exp_logits = np.exp(logits - np.max(logits))
    probabilities = exp_logits / exp_logits.sum()
    
    results = {CLASS_NAMES[i]: float(prob) for i, prob in enumerate(probabilities)}
    
    return results, inference_time

def create_probability_chart(results):
    """Создать plotly столбчатую диаграмму для вероятностей."""
    classes = list(results.keys())
    probs = list(results.values())
    emojis = [CLASS_EMOJIS[c] for c in classes]
    
    # Сортировка по вероятности
    sorted_indices = np.argsort(probs)[::-1]
    classes = [classes[i] for i in sorted_indices]
    probs = [probs[i] for i in sorted_indices]
    emojis = [emojis[i] for i in sorted_indices]
    
    # Создание цветового градиента
    colors = ['#667eea', '#764ba2', '#f43f5e']
    
    fig = go.Figure(data=[
        go.Bar(
            x=probs,
            y=[f"{emoji} {cls}" for emoji, cls in zip(emojis, classes)],
            orientation='h',
            marker=dict(
                color=probs,
                colorscale=[[0, '#f43f5e'], [0.5, '#764ba2'], [1, '#667eea']],
                showscale=False
            ),
            text=[f'{p*100:.1f}%' for p in probs],
            textposition='outside'
        )
    ])
    
    fig.update_layout(
        title='Уверенность классификации',
        xaxis_title='Вероятность',
        yaxis_title='Класс',
        xaxis=dict(range=[0, 1], tickformat='.0%'),
        height=300,
        margin=dict(l=0, r=0, t=50, b=0)
    )
    
    return fig

# Основное приложение
def main():
    # Заголовок
    st.title("🎯 Классификатор одежды")
    st.markdown("### Система распознавания моды на основе AI")
    
    # Боковая панель
    with st.sidebar:
        st.header("ℹ️ О приложении")
        st.markdown("""
        Это приложение классифицирует предметы одежды на три категории:
        - 👕 **Футболки**
        - 👟 **Кроссовки**
        - 👖 **Штаны**
        
        **Технологии:**
        - Модель глубокого обучения (EfficientNet/ResNet)
        - ONNX Runtime для быстрого инференса
        - Обучена на пользовательском датасете
        """)
        
        st.header("📊 Статистика модели")
        st.metric("Точность", ">90%")
        st.metric("Скорость инференса", "<100мс")
        st.metric("Размер модели", "~20МБ")
    
    # Загрузка модели
    try:
        ort_session = load_model()
        st.success("✅ Модель успешно загружена!")
    except Exception as e:
        st.error(f"❌ Не удалось загрузить модель: {str(e)}")
        return
    
    # Основное содержимое
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📸 Загрузка изображения")
        
        # Загрузчик файлов
        uploaded_file = st.file_uploader(
            "Выберите изображение одежды...",
            type=['jpg', 'jpeg', 'png'],
            help="Загрузите чёткое изображение предмета одежды"
        )

        image_source = uploaded_file
        
        if image_source:
            image = Image.open(image_source)
            st.image(image, caption="Исходное изображение", use_container_width=True)
    
    with col2:
        st.header("🔍 Результаты предсказания")
        
        if image_source:
            with st.spinner('Анализ изображения...'):
                try:
                    results, inference_time = classify_image(image, ort_session)
                    
                    # Отображение главного предсказания
                    top_class = max(results, key=results.get)
                    top_prob = results[top_class]
                    emoji = CLASS_EMOJIS[top_class]
                    
                    st.markdown(f"### Предсказание: {emoji} **{top_class.upper()}**")
                    st.progress(top_prob)
                    st.caption(f"Уверенность: {top_prob*100:.1f}%")
                    
                    # Отображение диаграммы вероятностей
                    fig = create_probability_chart(results)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Отображение метрик
                    col_metric1, col_metric2 = st.columns(2)
                    with col_metric1:
                        st.metric("Время инференса", f"{inference_time:.1f} мс")
                    with col_metric2:
                        confidence_level = "Высокий" if top_prob > 0.8 else "Средний" if top_prob > 0.5 else "Низкий"
                        st.metric("Уровень уверенности", confidence_level)
                    
                    # Подробные результаты
                    with st.expander("📊 Подробные оценки"):
                        for cls, prob in sorted(results.items(), key=lambda x: x[1], reverse=True):
                            st.write(f"{CLASS_EMOJIS[cls]} {cls}: {prob*100:.2f}%")
                            st.progress(prob)
                    
                except Exception as e:
                    st.error(f"❌ Ошибка при классификации: {str(e)}")
        else:
            st.info("👈 Пожалуйста, загрузите изображение или сделайте фото для начала классификации")
    
if __name__ == "__main__":
    main()

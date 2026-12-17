import streamlit as st
import numpy as np
import keras
from PIL import Image
import matplotlib.pyplot as plt

st.title("Clasificador de Dígitos MNIST con Keras")
st.write("Sube una imagen con un dígito escrito a mano para que el modelo realice la predicción.")

@st.cache_resource
def load_model():
    return keras.models.load_model('modelo_mnist.keras')

try:
    model = load_model()
    st.success("Modelo cargado correctamente.")
except Exception as e:
    st.error(f"Error al cargar el modelo: {e}")

uploaded_file = st.file_uploader("Selecciona una imagen...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert('L')
    st.image(img, caption='Imagen subida', width=150)
    
    img_resized = img.resize((28, 28))
    
    img_array = np.array(img_resized, dtype='float32')
    
    img_normalized = (img_array / 255.0) - 0.5
    
    img_flattened = img_normalized.reshape(1, 784)
    
    prediction = model.predict(img_flattened)[0]
    predicted_digit = np.argmax(prediction)
    
    st.subheader(f"Predicción: El dígito es un {predicted_digit}")
    
    fig, ax = plt.subplots()
    bars = ax.bar(range(10), prediction, color='skyblue')
    ax.set_xticks(range(10))
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Dígitos")
    ax.set_ylabel("Probabilidad / Confianza")
    ax.set_title("Distribución de Predicción")
    
    for bar in bars:
        yval = bar.get_height()
        if yval > 0.05:
            ax.text(bar.get_x() + bar.get_width()/2, yval + 0.01, f"{yval:.2f}", ha='center', va='bottom', fontsize=8)
            
    st.pyplot(fig)
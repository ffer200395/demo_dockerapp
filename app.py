import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Configuración básica
st.set_page_config(page_title="Demo Data App", layout="centered")

# Título
st.title("📊 Demo App - Data Science")
st.write("Una app simple para demostrar interactividad con Streamlit")

# -------------------------
# INPUT USUARIO
# -------------------------
st.sidebar.header("⚙️ Parámetros")

num_samples = st.sidebar.slider("Número de muestras", 10, 500, 100)
noise = st.sidebar.slider("Ruido", 0.0, 1.0, 0.2)

# -------------------------
# GENERACIÓN DE DATOS
# -------------------------
np.random.seed(42)
x = np.linspace(0, 10, num_samples)
y = 2 * x + 1 + np.random.normal(0, noise * 10, num_samples)

df = pd.DataFrame({"X": x, "Y": y})

st.subheader("📄 Datos generados")
st.dataframe(df.head())

# -------------------------
# VISUALIZACIÓN
# -------------------------
st.subheader("📈 Gráfico")

fig, ax = plt.subplots()
ax.scatter(df["X"], df["Y"])
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_title("Relación X vs Y")

st.pyplot(fig)

# -------------------------
# "MODELO" SIMPLE
# -------------------------
st.subheader("🤖 Modelo simple (Regresión lineal)")

coef = np.polyfit(df["X"], df["Y"], 1)
pred = np.poly1d(coef)

st.write(f"Pendiente: {coef[0]:.2f}")
st.write(f"Intercepto: {coef[1]:.2f}")

# Gráfico con modelo
fig2, ax2 = plt.subplots()
ax2.scatter(df["X"], df["Y"], label="Datos")
ax2.plot(df["X"], pred(df["X"]), label="Modelo")
ax2.legend()

st.pyplot(fig2)

# -------------------------
# PREDICCIÓN
# -------------------------
st.subheader("🔮 Predicción")

input_x = st.number_input("Introduce un valor de X", value=5.0)
prediction = pred(input_x)

st.success(f"Predicción para X={input_x}: {prediction:.2f}")
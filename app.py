import streamlit as st
import pandas as pd
import numpy as np
import joblib
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# Configuración de la página de Streamlit
st.set_page_config(page_title="Billboard Predictor AI", page_icon="🎵", layout="centered")

# 1. Definir el esquema estructurado de salida de Gemini con Pydantic
class SongMetadata(BaseModel):
    chart_date: int = Field(description="Estimated release or chart date in YYYYMMDD format (e.g. 20240816)")
    durationSeg: float = Field(description="Duration of the song in seconds")
    anioNacimiento: float = Field(description="Year of birth of the primary artist or average if multiple")
    mood: str = Field(description="One of: Brooding, Energizing, Excited, Yearning, Empowering, Cool, Sensual, Sophisticated, Peaceful, Sentimental, Lively, Easygoing, Stirring")
    tempo: str = Field(description="One of: Medium Tempo, Slow Tempo, Fast Tempo")
    genre: str = Field(description="One of: Traditional, Pop, Urban, Alternative & Punk, Electronica, Rock, Other, Soundtrack, Jazz")
    artist_type: str = Field(description="One of: Male, Female, Mixed")

# Título de la Aplicación
st.title("🎵 Billboard Top 1 Predictor AI")
st.write("Descubre si tu canción favorita tiene el potencial para entrar en los primeros puestos de la lista Billboard usando Inteligencia Artificial.")

# Sidebar para el manejo seguro de credenciales
st.sidebar.header("⚙️ Configuración")
gemini_key = st.sidebar.text_input("Introduce tu GEMINI_API_KEY:", type="password")

# Formulario principal
with st.form("song_form"):
    st.subheader("🔍 Datos de la Canción")
    titulo = st.text_input("Título de la Canción", placeholder="Ej. Die With A Smile")
    artista = st.text_input("Artista / Banda", placeholder="Ej. Bruno Mars & Lady Gaga")
    submitted = st.form_submit_button("Analizar y Predecir")

if submitted:
    if not gemini_key:
        st.error("⚠️ Por favor, introduce tu GEMINI_API_KEY en el panel lateral izquierdo.")
    elif not titulo or not artista:
        st.warning("⚠️ Por favor, completa el título de la canción y el artista.")
    else:
        try:
            with st.spinner("🤖 Gemini está analizando e investigando la información de la canción..."):
                # Inicializar el cliente de GenAI de Google
                client = genai.Client(api_key=gemini_key)
                
                prompt = f"""
                Analyze the song '{titulo}' by '{artista}'. 
                Retrieve or estimate the following metadata based on real-world information:
                - Estimated chart or release date in YYYYMMDD format.
                - Duration of the song in seconds.
                - Birth year of the artist (or main artist).
                - Most accurate mood description (choose only from the allowed options).
                - Tempo category (choose only from the allowed options).
                - Genre category (choose only from the allowed options).
                - Artist type (choose only from the allowed options).
                """
                
                response = client.models.generate_content(
                    model='gemini-3.5-flash-lite',
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=SongMetadata,
                        temperature=0.1
                    ),
                )
                
                metadata = SongMetadata.model_validate_json(response.text)
            
            # Mostrar la información recuperada de forma atractiva
            st.success("✅ Información de la canción obtenida con éxito:")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("📅 Fecha de Lanzamiento", str(metadata.chart_date))
                st.metric("⏱️ Duración (Segundos)", f"{metadata.durationSeg} s")
                st.metric("🎂 Año de Nacimiento Artista", int(metadata.anioNacimiento))
            with col2:
                st.markdown(f"**🎭 Mood:** {metadata.mood}")
                st.markdown(f"**🥁 Tempo:** {metadata.tempo}")
                st.markdown(f"**🎸 Género:** {metadata.genre}")
                st.markdown(f"**👥 Tipo de Artista:** {metadata.artist_type}")
            
            # Carga del modelo entrenado y preparación de features
            with st.spinner("🔮 Ejecutando el modelo RandomForest..."):
                # Cargar el modelo
                modelo_rf = joblib.load('/content/modelo_random_forest.joblib')
                
                # Definir exactamente las columnas esperadas durante el entrenamiento
                columnas_entrenamiento = [
                    'chart_date', 'durationSeg', 'anioNacimiento', 'mood_Brooding',
                    'mood_Cool', 'mood_Defiant', 'mood_Easygoing', 'mood_Empowering',
                    'mood_Energizing', 'mood_Excited', 'mood_Lively', 'mood_Melancholy',
                    'mood_Other', 'mood_Peaceful', 'mood_Rowdy', 'mood_Sensual',
                    'mood_Sentimental', 'mood_Sophisticated', 'mood_Stirring', 'mood_Urgent',
                    'mood_Yearning', 'tempo_Medium Tempo', 'tempo_Slow Tempo', 'genre_Electronica',
                    'genre_Jazz', 'genre_Other', 'genre_Pop', 'genre_Rock', 'genre_Soundtrack',
                    'genre_Traditional', 'genre_Urban', 'artist_type_Male', 'artist_type_Mixed'
                ]
                
                # Crear el DataFrame inicial
                input_df = pd.DataFrame([{
                    'chart_date': metadata.chart_date,
                    'durationSeg': metadata.durationSeg,
                    'anioNacimiento': metadata.anioNacimiento,
                    'mood': metadata.mood,
                    'tempo': metadata.tempo,
                    'genre': metadata.genre,
                    'artist_type': metadata.artist_type
                }])
                
                # Aplicar One-Hot encoding
                input_encoded = pd.get_dummies(input_df, columns=['mood', 'tempo', 'genre', 'artist_type'])
                
                # Alinear las columnas con las esperadas por el modelo de forma robusta
                for col in columnas_entrenamiento:
                    if col not in input_encoded.columns:
                        input_encoded[col] = False
                
                input_encoded = input_encoded[columnas_entrenamiento]
                
                # Hacer predicción
                prediccion = modelo_rf.predict(input_encoded)[0]
                probabilidad = modelo_rf.predict_proba(input_encoded)[0][1]
            
            # Mostrar resultados del modelo
            st.subheader("🎯 Resultado de la Predicción")
            if prediccion == 1:
                st.balloons()
                st.success(f"🎉 **¡ÉXITO PROBABLE!** Se predice que '{titulo}' entrará al Top de Billboard con una probabilidad del **{probabilidad*100:.2f}%**.")
            else:
                st.info(f"📈 **Esfuerzo extra requerido:** El modelo predice que '{titulo}' tiene un **{probabilidad*100:.2f}%** de probabilidad de alcanzar el Billboard Top 1.")
            
            # Añadir un reproductor de audio simulado (Audio Preview)
            st.subheader("🎧 Preview de la canción")
            st.audio("https://www.soundhelix.com/examples/mp3/SoundHelix-Song-1.mp3", format="audio/mp3")
            st.caption("Nota: Este es un preview de audio de ejemplo para acompañar el análisis.")
            
        except Exception as e:
            st.error(f"❌ Ocurrió un error al procesar la solicitud: {str(e)}")

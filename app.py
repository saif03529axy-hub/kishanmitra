import io
import json
import os
import numpy as np
import requests
import streamlit as st
import tensorflow as tf
from gtts import gTTS
from PIL import Image

st.set_page_config(page_title="KisanMitra", page_icon="🌿", layout="wide")

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("kisan_model.keras")
    with open("class_names.json") as f:
        class_names = json.load(f)
    return model, class_names

model, class_names = load_model()

TREATMENT = {
    "Tomato___Early_blight": "Mancozeb ya Chlorothalonil spray karein, aur prabhavit patte hata dein.",
    "Tomato___Late_blight": "Metalaxyl ya Mancozeb spray karein, aur bimari wale paudhe ko jald hata dein.",
    "Tomato___healthy": "Paudha swasth hai. Niyamit paani aur dhoop ka dhyan rakhein.",
    "Potato___Early_blight": "Mancozeb ya Chlorothalonil spray karein, aur khet mein saaf-safai rakhein.",
}

def pretty(label):
    return label.replace("___", " - ").replace("_", " ")

def get_weather(city, api_key):
    r = requests.get(
        "https://api.openweathermap.org/data/2.5/weather",
        params={"q": city, "appid": api_key, "units": "metric"},
        timeout=10,
    )
    r.raise_for_status()
    data = r.json()
    return data["main"]["temp"], data["main"]["humidity"]

def make_audio(text):
    buf = io.BytesIO()
    gTTS(text=text, lang="hi").write_to_fp(buf)
    buf.seek(0)
    return buf

# ---------- Sidebar ----------
st.sidebar.header("Settings")
city = st.sidebar.text_input("Gaon/shahar ka naam", "Hisar")

API_KEY = os.getenv("OPENWEATHER_API_KEY", "")

# ---------- Main ----------
st.title("🌿 KisanMitra: Fasal Bimari Pehchan")

file = st.file_uploader("Patte ki photo chunein", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB")
    arr = np.array(img.resize((224, 224)), dtype=np.float32)
    preds = model.predict(arr[None, ...], verbose=0)[0]
    idx = int(np.argmax(preds))
    label = class_names[idx]
    conf = float(preds[idx]) * 100
    treatment = TREATMENT.get(label, "Treatment ki jaankari uplabdh nahi hai.")

    left, right = st.columns([1, 1])

    with left:
        st.image(img, caption="Aapki photo", use_container_width=True)

    with right:
        st.subheader(f"Bimari: {pretty(label)}")
        st.metric("Confidence", f"{conf:.1f}%")
        st.info(treatment)
        if conf < 60:
            st.warning("Confidence kam hai. Krishi vigyan kendra se sampark karein.")

        # Hindi awaaz
        st.subheader("Awaaz mein sunein")
        if st.button("🔊 Hindi mein sunao"):
            text = (f"Bimari {pretty(label)} hai. "
                    f"Confidence {conf:.0f} pratishat. {treatment}")
            try:
                st.audio(make_audio(text), format="audio/mp3")
            except Exception:
                st.warning("Awaaz nahi ban payi. Internet connection check karein.")

        st.subheader("Mausam ka risk")
        if API_KEY and city:
            try:
                temp, humidity = get_weather(city, API_KEY)
                st.write(f"**{city}**: temperature {temp}°C, nami {humidity}%")
                if humidity >= 80 and 15 <= temp <= 28:
                    st.error("Fungal bimari ka khatra zyada hai. Aaj spray karne ka vichar karein.")
                else:
                    st.success("Abhi mausam mein fungal bimari ka khatra kam hai.")
            except Exception:
                st.warning("Mausam ki jaankari nahi mili. City ka naam check karein.")
        else:
            st.caption("Mausam alert ke liye API key daalein.")
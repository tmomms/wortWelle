# Немецкие слова -> MP3 с паузами
# Запуск: streamlit run vokabeln_audio.py
from pathlib import Path

import lameenc
import numpy as np
import pandas as pd
import streamlit as st
from piper import PiperVoice, SynthesisConfig
from piper.download_voices import download_voice

RATE = 22050  # частота звука голосов Piper (medium и high)
FOLDER = Path(__file__).parent  # голоса лежат рядом с программой


@st.cache_resource(show_spinner="Скачиваю голоса, это только при первом запуске...")
def get_voices():
    for name in ("de_DE-thorsten-high", "de_DE-kerstin-low",
                 "de_DE-ramona-low", "ru_RU-irina-medium"):
        if not (FOLDER / f"{name}.onnx").exists():
            download_voice(name, FOLDER)


@st.cache_resource
def load_voice(name):
    return PiperVoice.load(FOLDER / f"{name}.onnx")


@st.cache_data(show_spinner=False)
def speak(text, voice, stretch=1.0):
    """Озвучивает текст голосом Piper (PCM)."""
    config = SynthesisConfig(length_scale=stretch)
    chunks = load_voice(voice).synthesize(text, syn_config=config)
    sound = b"".join(c.audio_int16_bytes for c in chunks)
    rate = load_voice(voice).config.sample_rate
    if rate != RATE:  # голоса low записаны на другой частоте
        x = np.frombuffer(sound, dtype=np.int16)
        t = np.arange(int(len(x) * RATE / rate)) * rate / RATE
        sound = np.interp(t, np.arange(len(x)), x).astype(np.int16).tobytes()
    return sound


def silence(seconds):
    return b"\x00\x00" * int(RATE * seconds)


def to_mp3(pcm):
    enc = lameenc.Encoder()
    enc.set_bit_rate(64)
    enc.set_in_sample_rate(RATE)
    enc.set_channels(1)
    enc.set_quality(2)
    return bytes(enc.encode(pcm) + enc.flush())


st.title("Немецкие слова → MP3")

file = st.file_uploader("Excel: колонка A — немецкий, колонка B — русский", type=["xlsx"])
think = st.slider("Пауза, чтобы вспомнить (сек)", 1.0, 8.0, 3.5, 0.5)
gap = st.slider("Пауза между словами (сек)", 0.5, 6.0, 2.0, 0.5)
stretch = st.slider("Замедление немецкой речи (больше = медленнее)", 1.0, 2.5, 1.7, 0.1)
get_voices()
de_list = sorted((p.stem for p in FOLDER.glob("de_DE-*.onnx")), reverse=True)
ru_list = sorted(p.stem for p in FOLDER.glob("ru_RU-*.onnx"))
if not de_list or not ru_list:
    st.error("Голоса не найдены. Скачайте их в ту же папку, где лежит программа.")
    st.stop()
de_voice = st.selectbox("Немецкий голос", de_list)
ru_voice = st.selectbox("Русский голос", ru_list)

sample = st.text_input("Проба немецкого голоса", "Die Anbindung an öffentliche Verkehrsmittel")
if st.button("Послушать пробу"):
    st.audio(to_mp3(speak(sample, de_voice, stretch)), format="audio/mp3")

if file:
    sheets = pd.read_excel(file, sheet_name=None, header=None, dtype=str)
    tables = []
    for sheet in sheets.values():
        text = " ".join(sheet.fillna("").astype(str).values.flatten())
        if "экспортирован из Numbers" in text or "exported from Numbers" in text:
            continue  # пояснительный лист, который добавляет Numbers
        sheet = sheet.dropna(axis=1, how="all")
        if sheet.shape[1] < 2:
            continue
        sheet = sheet.iloc[:, :2].dropna()
        sheet.columns = ["Немецкий", "Русский"]
        tables.append(sheet)
    if not tables:
        st.error("Не нашёл двух колонок: немецкий и русский.")
        st.stop()
    table = pd.concat(tables, ignore_index=True)
    words = table.values.tolist()
    st.write(f"Найдено слов: {len(words)}")
    st.dataframe(table)

    if words and st.button("Создать MP3"):
        bar = st.progress(0.0)
        parts = []
        try:
            for i, (de, ru) in enumerate(words):
                german = speak(de.strip(), de_voice, stretch)
                russian = speak(ru.strip(), ru_voice)
                parts += [russian, silence(think), german, silence(1), german]
                parts.append(silence(gap))
                bar.progress((i + 1) / len(words))
            st.session_state.mp3 = to_mp3(b"".join(parts))
        except Exception as e:
            st.error(f"Не получилось (пришлите этот текст в чат): {e}")

if "mp3" in st.session_state:
    st.audio(st.session_state.mp3, format="audio/mp3")
    st.download_button("Скачать MP3", st.session_state.mp3, "vokabeln.mp3", "audio/mpeg")

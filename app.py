# Немецкие слова -> MP3 с паузами
# Запуск: streamlit run vokabeln_audio.py
import random
import re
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


SHORT = {"jmd": "jemand", "jmdn": "jemanden", "jmdm": "jemandem",
         "jmds": "jemandes", "etw": "etwas"}


GRAMMAR = r"\+|\b(Akk|Dat|Gen|Nom|Inf|Pl)\b"
PREPS = ("an auf aus bei durch für gegen in mit nach ohne über um unter "
         "von vor zu").split()
NOTES = r"разг|груб|пренебр|офиц|устар|мед\.|пословица|грамм"


def strip_notes(text, german, preps):
    """Убирает пометки в скобках только из озвучки (на экране они остаются)."""
    def replace(m):
        inner = m.group(1)
        if german and re.search(GRAMMAR, inner):
            found = [w for w in re.findall(r"\w+", inner) if w in PREPS]
            return " " + " ".join(found) if preps else " "
        if german and re.search("[а-яё]", inner, re.I):
            return " "  # русские пометки немецким голосом не читаем
        if re.search(NOTES, inner):
            return " "
        return " " + inner + " "
    return re.sub(r"\(([^()]*)\)", replace, text)


def clean_parts(text, german=False, preps=True):
    """Делит по / , ; и убирает знаки, чтобы голос их не читал."""
    for short, full in SHORT.items():
        text = re.sub(rf"\b{short}\b\.?", full, text)
    text = strip_notes(text.replace("|", ""), german, preps)
    parts = []
    for piece in re.split(r"[/\\,;]+", text):
        piece = piece.strip()
        if german and piece.startswith("-"):
            continue  # окончание множественного числа: -en, -n
        piece = re.sub(r"[^\w\s\-’'\u0301]|_", " ", piece)
        piece = " ".join(w for w in piece.split() if w.strip("-"))
        if piece:
            parts.append(piece)
    return parts


def say(text, voice, stretch=1.0, german=False, preps=True):
    return silence(0.4).join(
        speak(p, voice, stretch) for p in clean_parts(text, german, preps))


def word_key(german):
    """Ключ для поиска повторов: без скобок, знака | и множественного числа."""
    text = re.sub(r"\([^()]*\)", " ", german.replace("|", ""))
    text = re.sub(r",\s*(-\S*|[A-ZÄÖÜ]\S*)?\s*$", "", text.strip())
    return " ".join(text.lower().split())


def remove_repeats(table):
    """Оставляет каждое слово один раз, разные переводы объединяет."""
    found = {}
    for de, ru, theme in table.values.tolist():
        key = word_key(de)
        if key not in found:
            found[key] = [de.strip(), ru.strip(), theme]
        elif ru.strip().lower() not in found[key][1].lower():
            found[key][1] += "; " + ru.strip()
    return pd.DataFrame(found.values(), columns=table.columns)


def to_mp3(pcm):
    enc = lameenc.Encoder()
    enc.set_bit_rate(64)
    enc.set_in_sample_rate(RATE)
    enc.set_channels(1)
    enc.set_quality(2)
    return bytes(enc.encode(pcm) + enc.flush())


st.title("Немецкие слова → MP3")

file = st.file_uploader("Excel: A — немецкий, B — русский, C — тема (по желанию)", type=["xlsx"])
think = st.slider("Пауза, чтобы вспомнить (сек)", 1.0, 8.0, 3.5, 0.5)
gap = st.slider("Пауза между словами (сек)", 0.5, 6.0, 2.0, 0.5)
stretch = st.slider("Замедление немецкой речи (больше = медленнее)", 1.0, 2.5, 1.7, 0.1)
preps = st.checkbox("Озвучивать предлоги из скобок (an, auf, mit)", True)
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
    st.audio(to_mp3(say(sample, de_voice, stretch, True, preps)), format="audio/mp3")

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
        sheet = sheet.iloc[:, :3].dropna(subset=list(sheet.columns[:2]))
        if sheet.shape[1] == 2:
            sheet = sheet.assign(theme="")
        sheet.columns = ["Немецкий", "Русский", "Тема"]
        sheet = sheet.fillna({"Тема": ""})
        tables.append(sheet)
    if not tables:
        st.error("Не нашёл двух колонок: немецкий и русский.")
        st.stop()
    table = pd.concat(tables, ignore_index=True)
    # пропускаем строки с названиями колонок
    titles = ["немецкий", "немецкое слово", "deutsch"]
    table = table[~table["Немецкий"].str.strip().str.lower().isin(titles)]
    before = len(table)
    table = remove_repeats(table)
    st.write(f"Слов: {len(table)}, убрано повторов: {before - len(table)}")
    if table.empty:
        st.stop()
    table["Тема"] = table["Тема"].str.strip()
    theme = "Все слова"
    themes = sorted(t for t in table["Тема"].unique() if t)
    if themes:
        theme = st.selectbox("Тема", ["Все слова"] + themes)
        if theme != "Все слова":
            table = table[table["Тема"] == theme]
    size = int(st.number_input("Слов в уроке", 5, 100, 50, 5))
    count = (len(table) - 1) // size + 1
    lesson = st.selectbox(
        "Урок", range(1, count + 1),
        format_func=lambda n: f"Урок {n}: слова {(n - 1) * size + 1}–{min(n * size, len(table))}")
    table = table.iloc[(lesson - 1) * size:lesson * size]
    if st.checkbox("Перемешать слова внутри урока"):
        if st.button("Перемешать заново") or "seed" not in st.session_state:
            st.session_state.seed = random.randrange(1_000_000)
        order = list(range(len(table)))
        random.Random(st.session_state.seed).shuffle(order)
        table = table.iloc[order]
    words = table[["Немецкий", "Русский"]].values.tolist()
    st.dataframe(table, hide_index=True)

    if words and st.button("Создать MP3"):
        bar = st.progress(0.0)
        parts = []
        try:
            for i, (de, ru) in enumerate(words):
                german = say(de.strip(), de_voice, stretch, True, preps)
                russian = say(ru.strip(), ru_voice)
                parts += [russian, silence(think), german, silence(1), german]
                parts.append(silence(gap))
                bar.progress((i + 1) / len(words))
            st.session_state.mp3 = to_mp3(b"".join(parts))
            label = re.sub(r"\W+", "_", theme)
            st.session_state.name = f"{label}_urok_{lesson}.mp3"
        except Exception as e:
            st.error(f"Не получилось (пришлите этот текст в чат): {e}")

if "mp3" in st.session_state:
    st.audio(st.session_state.mp3, format="audio/mp3")
    st.download_button("Скачать MP3", st.session_state.mp3, st.session_state.name, "audio/mpeg")

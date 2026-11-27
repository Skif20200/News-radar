import streamlit as st
import requests
import pandas as pd
import sqlite3
from datetime import datetime
from transformers import pipeline
import time  # <-- Добавили библиотеку для паузы


# ==========================================
# 1. УМНАЯ НАСТРОЙКА БАЗЫ ДАННЫХ
# ==========================================
def init_db():
    conn = sqlite3.connect('news_history.db')
    cursor = conn.cursor()

    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='history';")
    table_exists = cursor.fetchone()

    if table_exists:
        cursor.execute("PRAGMA table_info(history);")
        columns = [info[1] for info in cursor.fetchall()]
        if 'importance' not in columns:
            cursor.execute("DROP TABLE history;")

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT,
            query TEXT,
            title TEXT,
            source TEXT,
            importance REAL
        )
    ''')
    conn.commit()
    conn.close()


def save_to_db(query, df):
    conn = sqlite3.connect('news_history.db')
    cursor = conn.cursor()
    current_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for _, row in df.iterrows():
        cursor.execute('''
            SELECT id FROM history WHERE title = ? AND source = ?
        ''', (row['title'], row['source']['name']))

        if not cursor.fetchone():
            cursor.execute('''
                INSERT INTO history (date, query, title, source, importance)
                VALUES (?, ?, ?, ?, ?)
            ''', (current_date, query, row['title'], row['source']['name'], row['importance']))

    conn.commit()
    conn.close()


# ==========================================
# 2. КЛАССЫ (ООП)
# ==========================================
class NewsFetcher:
    def __init__(self, api_key):
        self.api_key = api_key
        self.base_url = "https://gnews.io/api/v4/search"

    def get_news(self, query, count):
        params = {
            "q": query,
            "lang": "ru",
            "token": self.api_key,
            "max": count
        }
        try:
            response = requests.get(self.base_url, params=params, timeout=10)
            response.raise_for_status()
            return response.json().get("articles", [])
        except requests.exceptions.RequestException as e:
            st.error(f"Ошибка при запросе к API: {e}")
            return []


class ImportanceAnalyzer:
    def __init__(self):
        self.model = pipeline("zero-shot-classification", model="cross-encoder/nli-deberta-v3-small")

    def get_importance(self, text):
        try:
            candidate_labels = ["важная срочная новость", "обычная повседневная новость"]
            result = self.model(text[:512], candidate_labels)
            scores_dict = dict(zip(result['labels'], result['scores']))
            return scores_dict.get("важная срочная новость", 0.0) * 100
        except Exception:
            return 0.0


# ==========================================
# 3. ИНТЕРФЕЙС STREAMLIT
# ==========================================
st.set_page_config(page_title="Новостной Радар v5.0", layout="wide")
init_db()

st.title("🚨 Новостной Радар: Система выявления главных событий")
st.markdown("Нейросеть анализирует заголовки и находит самые важные и горячие новости.")

tab1, tab2 = st.tabs(["🔥 Анализ важности", "🗄️ Архив"])

# --- ВКЛАДКА 1: АНАЛИЗ ---
with tab1:
    col1, col2 = st.columns(2)
    with col1:
        category_map = {
            "Технологии": "technology",
            "Бизнес": "business",
            "Спорт": "sports",
            "Наука": "science",
            "Здоровье": "health",
            "Общие новости": "general"
        }
        selected_cat_ru = st.selectbox("Выберите тематику:", options=list(category_map.keys()))
        query = category_map[selected_cat_ru]

    with col2:
        num_news = st.slider("Сколько новостей проверить?", min_value=3, max_value=10, value=5)

    if st.button("🔍 Сканировать новости", type="primary"):
        @st.cache_data(ttl=600)
        def cached_fetch(query, count):
            fetcher = NewsFetcher(st.secrets["GNEWS_API_KEY"])
            return fetcher.get_news(query, count)


        with st.spinner("Собираем данные из GNews..."):
            news_data = cached_fetch(query, num_news)

        if news_data:
            df = pd.DataFrame(news_data)


            @st.cache_resource(show_spinner=False)
            def get_analyzer():
                return ImportanceAnalyzer()


            with st.spinner("Нейросеть читает новости и пьет кофе... ☕ Подождите немного"):
                analyzer = get_analyzer()
                df['importance'] = df['title'].apply(analyzer.get_importance)

                # --- ИСКУССТВЕННАЯ ПАУЗА НА 2 СЕКУНДЫ ---
                time.sleep(2)

            df = df.sort_values(by='importance', ascending=False).reset_index(drop=True)

            save_to_db(query, df)
            st.success("Сканирование завершено! Данные сохранены в архив.")

            # --- ТОП-3 САМЫХ ВАЖНЫХ СОБЫТИЯ ---
            st.subheader("🏆 Топ-3 главных события")
            top3 = df.head(3)

            cols = st.columns(3)
            for idx, (index, row) in enumerate(top3.iterrows()):
                with cols[idx]:
                    border_color = "#ff4b4b" if row['importance'] > 70 else "#f0f2f6"
                    st.markdown(f"""
                        <div style="border: 2px solid {border_color}; padding: 15px; border-radius: 10px; height: 100%;">
                            <h4 style="margin-top:0;">{idx + 1}. {row['title']}</h4>
                            <p style="color:gray; font-size:14px;">{row['source']['name']}</p>
                            <p><b>Важность: {row['importance']:.1f}%</b></p>
                        </div>
                    """, unsafe_allow_html=True)

            st.divider()

            # --- ОБЩИЙ СПИСОК С ПРОГРЕСС-БАРАМИ ---
            st.subheader("📋 Полный список новостей")

            for index, row in df.iterrows():
                if row['importance'] > 70:
                    icon = "🔥"
                    color = "red"
                elif row['importance'] > 40:
                    icon = "⚠️"
                    color = "orange"
                else:
                    icon = "📰"
                    color = "gray"

                with st.container(border=True):
                    st.markdown(f"#### {icon} {row['title']}")
                    st.markdown(f"**Источник:** {row['source']['name']} | **Дата:** {row['publishedAt'][:10]}")

                    st.progress(row['importance'] / 100)
                    st.markdown(f"**Рейтинг важности:** :{color}[**{row['importance']:.1f}%**]")

                    if 'url' in row:
                        st.markdown(f"[Читать полностью]({row['url']})")

            # --- ЭКСПОРТ В EXCEL ---
            export_df = df[['title', 'source', 'importance']].copy()
            export_df['source'] = export_df['source'].apply(lambda x: x['name'])
            export_df.columns = ['Заголовок', 'Источник', 'Важность (%)']

            csv = export_df.to_csv(index=False, sep=";").encode('utf-8-sig')
            st.download_button("📥 Скачать отчет для Excel", data=csv, file_name='importance_report.csv',
                               mime='text/csv')

# --- ВКЛАДКА 2: АРХИВ ---
with tab2:
    st.subheader("🗄️ Архив отсканированных новостей")

    if st.button("🗑️ Очистить архив", type="secondary"):
        conn = sqlite3.connect('news_history.db')
        cursor = conn.cursor()
        cursor.execute("DELETE FROM history")
        conn.commit()
        conn.close()
        st.success("Архив успешно очищен!")
        st.rerun()

    conn = sqlite3.connect('news_history.db')
    history_df = pd.read_sql_query("SELECT * FROM history ORDER BY importance DESC", conn)
    conn.close()

    if not history_df.empty:
        st.dataframe(history_df[['date', 'query', 'title', 'source', 'importance']], use_container_width=True)
    else:
        st.info("Архив пуст. Запустите сканирование на первой вкладке.")
"""Streamlit search interface for the LangGraph RAG project."""
from time import perf_counter
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

from lab4_graph import workflow
from lab4_index import INDEX, SOURCES, counts

EXAMPLES = (
    ("Новости", ":material/newspaper:", "Как называется таблоид, с которым судилась Шэрон Осборн?"),
    ("Технологии", ":material/memory:", "Кто обратил внимание на изменения условий SoundCloud для обучения исскуственного интеллекта?"),
    ("Исследования", ":material/science:", "What type of scattering is studied in the abstract of «A-dependence of hadronization in nuclei»?"),
    ("Составной вопрос", ":material/account_tree:", "Как называется таблоид, с которым судилась Шэрон Осборн? Кто обратил внимание на изменения условий SoundCloud для обучения искусственного интеллекта?"),
    ("Веб-поиск", ":material/language:", "Who won a libel case over Ozzy Osbourne health allegations in 2009? Поищи в интернете."),
    ("Знакомство", ":material/chat_bubble_outline:", "Привет! Что ты умеешь?"),
)

st.set_page_config(page_title="Поиск по документам", page_icon=":material/manage_search:", layout="wide")
history = st.session_state.setdefault("conversations", {}).setdefault("Лабораторная № 4", [])

st.title("Поиск по документам")
st.caption("Задайте вопрос. Ответ может опираться на Хабр, Ленту.ру, arXiv или результаты веб-поиска.")


@st.cache_data
def index_summary(modified):
    return counts()


def show_document(document, quote=None):
    metadata = document.metadata
    title = metadata.get("title") or "Документ"
    source = SOURCES.get(metadata.get("source"), metadata.get("source")) or "Учебный корпус"
    if source == "web":
        source = metadata.get("site") or "Веб-источник"
    with st.expander(f"{source} · {title}", expanded=bool(quote)):
        if quote:
            st.markdown(f"> {quote}")
        url = metadata.get("url")
        if url and urlparse(url).scheme in {"http", "https"}:
            st.link_button("Открыть источник", url)
        if metadata.get("retrievers"):
            st.caption(metadata["retrievers"])
        if not quote:
            st.text(document.page_content)


def show_reply(entry):
    if "error" in entry:
        st.error(entry["error"])
    for result in entry.get("answers", []):
        if len(entry["answers"]) > 1:
            st.markdown(f"**{result['question']}**")
        if result["kind"] == "web":
            st.caption("Ответ по веб-источнику")
        if result["kind"] == "fallback":
            st.warning("Ответ модели из общих знаний. Подтверждение в корпусе и веб-выдаче отсутствует.")
        st.markdown(result["answer"])
        if result.get("document"):
            show_document(result["document"], result.get("quote"))
        if result.get("matches"):
            st.caption("Найденные фрагменты для самостоятельной проверки")
            for document in result["matches"]:
                show_document(document)
    if entry.get("steps"):
        with st.expander("Промежуточные результаты"):
            for step in entry["steps"]:
                st.markdown(f"**{step['Этап']}**")
                st.write(step["Результат"])
                st.caption(f"{step['Секунды']:.2f} с")
    if "duration" in entry:
        st.caption(f"{entry['duration']:.1f} с")


def dashboard(entries):
    requests = [entry for entry in entries if entry.get("steps")]
    if not requests:
        st.info("После первого запроса здесь появятся время, токены и расчётная стоимость.")
        return
    rows = pd.DataFrame([
        {"Запрос": number, **step}
        for number, entry in enumerate(requests, 1)
        for step in entry["steps"]
    ])
    st.caption("Оценка локального запуска = длительность этапа × ставка за час ÷ 3600. "
               "Токены сообщает Ollama. В итог входят повторные этапы.")
    metrics = st.columns(4)
    metrics[0].metric("Запросы", len(requests), border=True)
    metrics[1].metric("Оценка за серию", f"{rows['Оценка, ₽'].sum():.4f} ₽", border=True)
    metrics[2].metric("Время этапов", f"{rows['Секунды'].sum():.1f} с", border=True)
    total_tokens = rows["Входные токены"].sum() + rows["Выходные токены"].sum()
    metrics[3].metric("Токены", f"{total_tokens:,}", border=True)
    totals = rows.groupby("Запрос", as_index=False)[
        ["Входные токены", "Выходные токены", "Секунды", "Оценка, ₽"]
    ].sum()
    st.subheader("По запросам")
    totals.insert(1, "Вопрос", [entry["question"] for entry in requests])
    st.dataframe(totals, hide_index=True, column_config={
        "Секунды": st.column_config.NumberColumn(format="%.2f"),
        "Оценка, ₽": st.column_config.NumberColumn(format="%.4f"),
    })
    selected = st.selectbox("Этапы запроса", list(range(1, len(requests) + 1)),
                            index=len(requests) - 1,
                            format_func=lambda i: f"{i}. {requests[i - 1]['question'][:90]}")
    selected_rows = rows[rows["Запрос"] == selected].drop(columns="Запрос")
    by_stage = selected_rows.groupby("Этап", sort=False, as_index=False)["Секунды"].sum()
    st.bar_chart(by_stage, x="Этап", y="Секунды", horizontal=True,
                 alt="Суммарная длительность каждого этапа выбранного запроса")
    st.dataframe(selected_rows, hide_index=True, column_config={
        "Секунды": st.column_config.NumberColumn(format="%.2f"),
        "Оценка, ₽": st.column_config.NumberColumn(format="%.4f"),
    })
    exported = rows.copy()
    exported.insert(1, "Вопрос", exported["Запрос"].map(
        {number: entry["question"] for number, entry in enumerate(requests, 1)}
    ))
    st.download_button("Скачать CSV", exported.to_csv(index=False).encode("utf-8-sig"),
                       file_name="rag-costs.csv", mime="text/csv")


def example_cards():
    selected = ""
    for start in range(0, len(EXAMPLES), 3):
        columns = st.columns(3, gap="small")
        for offset, (label, icon, question) in enumerate(EXAMPLES[start:start + 3]):
            with columns[offset], st.container(border=True, height="stretch"):
                st.markdown(f"**{icon} {label}**")
                st.caption(question)
                if st.button("Отправить", key=f"example_{start + offset}", width="stretch"):
                    selected = question
    return selected


with st.sidebar:
    st.subheader("Источники")
    if INDEX.exists():
        indexed = index_summary(INDEX.stat().st_mtime_ns)
        with st.container(border=True):
            st.metric("Документов в поиске", f"{sum(articles for _, articles, _ in indexed):,}".replace(",", " "))
            for source, articles, _ in indexed:
                count = f"{articles:,}".replace(",", " ")
                st.markdown(f"**{SOURCES[source]}** · {count}")
    else:
        st.warning("Соберите индекс командой python lab4_index.py.")
    with st.expander("Настройки затрат"):
        tariff = st.number_input("Расчётная ставка, ₽/час", min_value=0.0, value=10.0, step=1.0,
                                 help="Оценка = время выполнения этапа × ставка / 3600.")
    st.caption("Для веб-поиска текст подвопроса передаётся поисковым сервисам.")

dialog, cost_tab = st.tabs([":material/forum: Диалог", ":material/monitoring: Затраты"])
with dialog:
    for entry in history:
        with st.chat_message("user", avatar=":material/person:"):
            st.write(entry["question"])
        with st.chat_message("assistant", avatar=":material/manage_search:"):
            show_reply(entry)
    entered = st.chat_input("Напишите вопрос", key="query_Лабораторная № 4")
    if history:
        with st.expander("Примеры вопросов"):
            example = example_cards()
    else:
        st.subheader("Примеры вопросов")
        example = example_cards()
    question = (example or entered or "").strip()
    if question:
        with st.chat_message("user", avatar=":material/person:"):
            st.write(question)
        with st.chat_message("assistant", avatar=":material/manage_search:"):
            entry = {"question": question}
            start = perf_counter()
            status = st.status("Обрабатываем запрос", expanded=True)
            try:
                previous = [
                    pair for past in history for pair in [
                        ("Пользователь", past["question"]),
                        ("Помощник", " ".join(item["answer"] for item in past.get("answers", []))),
                    ]
                ]
                with status:
                    for update in workflow().stream(
                        {"question": question, "history": previous, "rub_per_hour": tariff},
                        config={"recursion_limit": 50}, stream_mode="updates",
                    ):
                        change = next(iter(update.values()))
                        entry["steps"] = change["steps"]
                        if "answers" in change:
                            entry["answers"] = change["answers"]
                        step = change["steps"][-1]
                        st.write(f"{step['Этап']} · {step['Результат']}")
                        status.update(label=step["Этап"])
                status.update(label="Готово", state="complete", expanded=False)
            except Exception as error:
                entry["error"] = f"{type(error).__name__}: {error}"
                status.update(label="Запрос завершился с ошибкой", state="error", expanded=False)
            entry["duration"] = perf_counter() - start
            history.append(entry)
            show_reply(entry)

with cost_tab:
    dashboard(history)

import os, tempfile
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
import matplotlib.pyplot as plt

OUT = "data/processed"

_orig_dataframe = st.dataframe

def _clean_dataframe(data=None, *args, **kwargs):
    if isinstance(data, pd.DataFrame) and "l_cat" in data.columns:
        data = data.dropna(axis=1, how="all").rename(columns={
            "l_cat": "Категория",
            "l_severity": "Тяжесть",
            "l_status": "Статус",
            "explanation": "Объяснение",
        })
    return _orig_dataframe(data, *args, **kwargs)

st.dataframe = _clean_dataframe

def read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig") if os.path.exists(path) else None

def load_results(outdir):
    return {
        "ranking": read_csv(os.path.join(outdir, "ranking.csv")),
        "llm": read_csv(os.path.join(outdir, "llm_results.csv")),
        "manual": read_csv(os.path.join(outdir, "manual_annotation.csv")),
    }

def run_pipeline(ru_bytes, en_bytes):
    import corpus_align as CA, translation_metrics as TM, segment_ranking as SR
    tmp = tempfile.mkdtemp()
    ru, en = os.path.join(tmp, "ru.txt"), os.path.join(tmp, "en.txt")
    open(ru, "wb").write(ru_bytes); open(en, "wb").write(en_bytes)
    out = os.path.join(tmp, "out")
    CA.run(ru, en, out, CA.labse_embedder())
    TM.run(os.path.join(out, "aligned.csv"), os.path.join(out, "metrics.csv"))
    SR.run(os.path.join(out, "metrics.csv"), out, top_n=20)
    return out

def build_report(d, llm=None):
    L = ["# Отчёт об анализе перевода (RU→EN)", ""]
    L.append(f"Сегментов (пар выравнивания): **{len(d)}**. Типы связей: " +
             ", ".join(f"{k}={v}" for k, v in d['type'].value_counts().items()) + ".")
    for col, name in [("labse_sim", "LaBSE (ru–en)"), ("chrF", "chrF (NLLB vs перевод)"), ("BLEU", "BLEU (NLLB vs перевод)")]:
        s = d[col].dropna()
        if len(s): L.append(f"- {name}: среднее {s.mean():.3f}, медиана {s.median():.3f}, мин {s.min():.3f}, макс {s.max():.3f}")
    art = d["type"].isin(["0:1", "1:0"]).sum()
    L += ["", f"Пар без соответствия с одной стороны (0:1, 1:0): {art}. Это вероятные артефакты выравнивания, их нужно проверить вручную, прежде чем называть пропуском или добавлением.", "",
          "## Топ-10 кандидатов на проверку", ""]
    top = d[~d["type"].isin(["0:1", "1:0"])].head(10)
    for _, r in top.iterrows():
        L += [f"**id {r['id']}** (балл {r['suspicion']:.2f}; {r['reasons']})", f"- RU: {r['ru']}", f"- EN: {r['en']}", ""]
    if llm is not None and "category" in llm.columns and llm["category"].notna().any():
        L += ["## Классификация LLM (30 сегментов)", "",
              "Категории: " + ", ".join(f"{k}={v}" for k, v in llm["category"].value_counts().items()),
              "Статусы: " + ", ".join(f"{k}={v}" for k, v in llm["status"].value_counts().items()), ""]
    L += ["## Оговорка", "Автоматические сигналы — подсказки для проверки, а не доказанные ошибки. "
          "Статус «ошибка» присваивается только после ручного анализа контекста и возможной переводческой стратегии."]
    return "\n".join(L)

def fig_hist(d):
    fig, ax = plt.subplots(figsize=(6, 3.5)); ax.hist(d["labse_sim"].dropna(), bins=25, color="#4C72B0")
    ax.set_title("Распределение близости LaBSE"); ax.set_xlabel("косинусная близость"); ax.set_ylabel("сегментов"); fig.tight_layout(); return fig

def fig_scatter(d):
    fig, ax = plt.subplots(figsize=(6, 4.5)); ax.scatter(d["labse_sim"], d["chrF"], s=14, alpha=.6, color="#55A868")
    t = d.nsmallest(10, "rank"); ax.scatter(t["labse_sim"], t["chrF"], s=30, color="#C44E52", label="топ-10 подозрительных")
    ax.set_xlabel("LaBSE (ru–en)"); ax.set_ylabel("chrF (NLLB vs перевод)"); ax.legend(); ax.set_title("LaBSE и chrF"); fig.tight_layout(); return fig

def fig_types(d):
    vc = d["type"].value_counts(); fig, ax = plt.subplots(figsize=(5, 3.5)); ax.bar(vc.index, vc.values, color="#8172B2")
    ax.set_title("Типы связей при выравнивании"); ax.set_ylabel("пар"); fig.tight_layout(); return fig

def fig_part(d):
    g = d.groupby("part")["suspicion"].mean(); fig, ax = plt.subplots(figsize=(5, 3.5)); ax.bar(g.index.astype(str), g.values, color="#CCB974")
    ax.set_title("Средняя подозрительность по частям"); ax.set_xlabel("часть"); fig.tight_layout(); return fig

def fig_llm(llm):
    vc = llm["category"].value_counts(); fig, ax = plt.subplots(figsize=(5, 3.5)); ax.bar(vc.index, vc.values, color="#4C72B0")
    ax.set_title("Категории проблем (LLM)"); ax.set_ylabel("сегментов"); fig.tight_layout(); return fig

def main():
    st.set_page_config(page_title="Анализ перевода RU→EN", layout="wide")
    st.title("Анализ качества художественного перевода (RU→EN)")
    st.caption("Модели Transformer (NLLB-200, LaBSE) и методы NLP. Результаты — подсказки для проверки, а не вердикты.")

    mode = st.sidebar.radio("Режим", ["Готовые результаты", "Новый анализ"])
    outdir = st.sidebar.text_input("Папка с результатами", OUT)

    if mode == "Новый анализ":
        ru_f = st.sidebar.file_uploader("Оригинал (.txt, UTF-8)", type=["txt"])
        en_f = st.sidebar.file_uploader("Перевод (.txt, UTF-8)", type=["txt"])
        if st.sidebar.button("Анализ") and ru_f is not None and en_f is not None:
            with st.spinner("Выравнивание, перевод NLLB и метрики… (на CPU это может занять много минут)"):
                st.session_state["outdir"] = run_pipeline(ru_f.getvalue(), en_f.getvalue())
        outdir = st.session_state.get("outdir", outdir)

    res = load_results(outdir)
    d = res["ranking"]
    if d is None:
        st.warning(f"Не найден {outdir}/ranking.csv. Сначала выполните конвейер или загрузите тексты в режиме «Новый анализ».")
        return

    t1, t2, t3, t4, t5, t6 = st.tabs(["Сводка", "Спорные сегменты", "Сегмент подробно", "Графики", "Разметка и сравнение", "Отчёт"])

    with t1:
        c = st.columns(4)
        c[0].metric("Сегментов", len(d)); c[1].metric("LaBSE, среднее", f"{d['labse_sim'].mean():.3f}")
        c[2].metric("chrF, среднее", f"{d['chrF'].mean():.1f}"); c[3].metric("BLEU, среднее", f"{d['BLEU'].mean():.1f}")
        st.write("Типы связей при выравнивании:", d["type"].value_counts().to_dict())
        art = int(d["type"].isin(["0:1", "1:0"]).sum())
        st.info(f"Пар без соответствия с одной стороны: {art}. Часто это артефакты выравнивания в коротких репликах, а не пропуски или добавления.")

    with t2:
        types = st.multiselect("Типы связей", sorted(d["type"].unique()), default=sorted(d["type"].unique()))
        n = st.slider("Сколько показать", 5, 100, 20)
        view = d[d["type"].isin(types)].head(n)
        cols = [c for c in ["rank", "id", "type", "suspicion", "reasons", "labse_sim", "chrF", "ru", "en", "nllb"] if c in view.columns]
        st.dataframe(view[cols].style.background_gradient(subset=["suspicion"], cmap="Reds"))

    with t3:
        sid = st.selectbox("Сегмент (id)", d.sort_values("id")["id"].tolist())
        r = d[d["id"] == sid].iloc[0]
        st.write(f"Тип: **{r['type']}**, балл подозрительности: **{r['suspicion']:.2f}**, причины: {r['reasons']}")
        a, b, c = st.columns(3)
        a.subheader("Оригинал (RU)"); a.write(r["ru"])
        b.subheader("Перевод (EN)"); b.write(r["en"])
        c.subheader("NLLB (контроль)"); c.write(r["nllb"])
        st.write(f"LaBSE: {r['labse_sim']}, chrF: {r['chrF']}, BLEU: {r['BLEU']}")

    with t4:
        a, b = st.columns(2)
        a.pyplot(fig_hist(d)); b.pyplot(fig_scatter(d))
        a, b = st.columns(2)
        a.pyplot(fig_types(d))
        if "part" in d.columns: b.pyplot(fig_part(d))
        if res["llm"] is not None and res["llm"]["category"].notna().any(): st.pyplot(fig_llm(res["llm"]))

    with t5:
        if res["manual"] is None or res["llm"] is None:
            st.info("Нужны manual_annotation.csv (ваша разметка) и llm_results.csv (ответы LLM).")
        else:
            try:
                import evaluation as E
                _, metrics = E.compare(os.path.join(outdir, "manual_annotation.csv"), os.path.join(outdir, "llm_results.csv"),
                                       os.path.join(outdir, "sample30.csv"), outdir)
                cp = os.path.join(outdir, "comparison.csv")
                if os.path.exists(cp): st.dataframe(pd.read_csv(cp, encoding="utf-8-sig"))
                img = os.path.join(outdir, "plots", "manual_vs_llm.png")
                if os.path.exists(img): st.image(img)
            except Exception as e:
                st.error(f"Не удалось сравнить разметку: {e}")

    with t6:
        report = build_report(d, res["llm"])
        st.markdown(report)
        st.download_button("Скачать отчёт (.md)", report, file_name="report.md")
        st.download_button("Скачать таблицу сегментов (.csv)", d.to_csv(index=False).encode("utf-8-sig"), file_name="ranking.csv")

if __name__ == "__main__":
    main()

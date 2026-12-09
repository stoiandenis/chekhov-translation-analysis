import argparse, os
import numpy as np
import pandas as pd

def pct_rank(s):
    return s.rank(pct=True, method="average")

def add_comet(df, model_name="Unbabel/wmt22-cometkiwi-da"):
    from comet import download_model, load_from_checkpoint
    model = load_from_checkpoint(download_model(model_name))
    ok = (df["ru"].fillna("").str.len() > 0) & (df["en"].fillna("").str.len() > 0)
    data = [{"src": r, "mt": e} for r, e in zip(df.loc[ok, "ru"], df.loc[ok, "en"])]
    out = model.predict(data, batch_size=16, gpus=1)
    df["comet"] = np.nan
    df.loc[ok, "comet"] = np.round(out.scores, 4)
    return df

def suspicion(df):
    d = df.copy()
    lr = d["len_ratio"].astype(float)
    d["abs_log_ratio"] = np.abs(np.log(lr.where(lr > 0)))
    sig = {
        "низкая близость LaBSE (ru–en)": 1 - pct_rank(d["labse_sim"]),
        "низкий chrF (NLLB vs перевод)": 1 - pct_rank(d["chrF"]),
        "NLLB далёк от перевода (LaBSE)": 1 - pct_rank(d["labse_nllb_vs_en"]),
        "необычное отношение длин": pct_rank(d["abs_log_ratio"]),
        "пропуск/добавление при выравнивании": d["type"].isin(["1:0", "0:1"]).astype(float),
    }
    w = {"низкая близость LaBSE (ru–en)": 0.35, "низкий chrF (NLLB vs перевод)": 0.20,
         "NLLB далёк от перевода (LaBSE)": 0.15, "необычное отношение длин": 0.20,
         "пропуск/добавление при выравнивании": 0.10}
    if "comet" in d.columns and d["comet"].notna().any():
        sig["низкий COMET (CometKiwi)"] = 1 - pct_rank(d["comet"])
        w = {"низкая близость LaBSE (ru–en)": 0.25, "низкий COMET (CometKiwi)": 0.25,
             "низкий chrF (NLLB vs перевод)": 0.15, "NLLB далёк от перевода (LaBSE)": 0.10,
             "необычное отношение длин": 0.15, "пропуск/добавление при выравнивании": 0.10}
    S = pd.DataFrame(sig).fillna(1.0)
    d["suspicion"] = sum(S[k] * v for k, v in w.items()).round(4)
    top2 = S.apply(lambda r: ", ".join(r.sort_values(ascending=False).index[:2]), axis=1)
    d["reasons"] = top2
    d["rank"] = d["suspicion"].rank(ascending=False, method="first").astype(int)
    return d.sort_values("rank")

def plots(d, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4)); ax.hist(d["labse_sim"].dropna(), bins=25, color="#4C72B0")
    ax.set_title("Распределение близости LaBSE (оригинал – перевод)"); ax.set_xlabel("косинусная близость"); ax.set_ylabel("число сегментов")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "hist_labse.png"), dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5)); top = d.nsmallest(0, "rank")
    ax.scatter(d["labse_sim"], d["chrF"], s=14, alpha=.6, color="#55A868")
    t = d.nsmallest(10, "rank"); ax.scatter(t["labse_sim"], t["chrF"], s=30, color="#C44E52", label="топ-10 подозрительных")
    ax.set_xlabel("LaBSE (ru–en)"); ax.set_ylabel("chrF (NLLB vs перевод)"); ax.legend(); ax.set_title("LaBSE и chrF по сегментам")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "scatter_labse_chrf.png"), dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4)); vc = d["type"].value_counts(); ax.bar(vc.index, vc.values, color="#8172B2")
    ax.set_title("Типы связей при выравнивании"); ax.set_ylabel("число пар")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "types_bar.png"), dpi=150); plt.close(fig)
    if "part" in d.columns:
        g = d.groupby("part")["suspicion"].mean()
        fig, ax = plt.subplots(figsize=(5, 4)); ax.bar(g.index.astype(str), g.values, color="#CCB974")
        ax.set_title("Средняя подозрительность по частям текста"); ax.set_xlabel("часть"); ax.set_ylabel("балл")
        fig.tight_layout(); fig.savefig(os.path.join(outdir, "suspicion_by_part.png"), dpi=150); plt.close(fig)

def summary(d, top_n):
    L = []
    L.append(f"Сегментов (пар выравнивания): {len(d)}")
    L.append("Типы связей: " + ", ".join(f"{k}={v}" for k, v in d["type"].value_counts().items()))
    for col, name in [("labse_sim", "LaBSE (ru–en)"), ("chrF", "chrF (NLLB vs перевод)"), ("BLEU", "BLEU (NLLB vs перевод)")]:
        s = d[col].dropna()
        if len(s): L.append(f"{name}: среднее {s.mean():.3f}, медиана {s.median():.3f}, мин {s.min():.3f}, макс {s.max():.3f}")
    if "comet" in d.columns and d["comet"].notna().any():
        s = d["comet"].dropna(); L.append(f"CometKiwi: среднее {s.mean():.3f}, медиана {s.median():.3f}")
    L.append(f"Сегментов с низкой уверенностью выравнивания: {int(d['low_conf'].sum())}" if "low_conf" in d.columns else "")
    L.append(f"Кандидатов в топ-{top_n} (первыми на ручную проверку): id = " + ", ".join(str(i) for i in d.head(top_n)["id"]))
    return "\n".join(x for x in L if x)

def run(inp="data/processed/metrics.csv", outdir="data/processed", top_n=20, use_comet=False):
    d = pd.read_csv(inp, encoding="utf-8-sig")
    if use_comet: d = add_comet(d)
    d = suspicion(d)
    os.makedirs(outdir, exist_ok=True)
    d.to_csv(os.path.join(outdir, "ranking.csv"), index=False, encoding="utf-8-sig")
    keep = [c for c in ["rank", "id", "type", "suspicion", "reasons", "labse_sim", "chrF", "comet", "ru", "en", "nllb"] if c in d.columns]
    d.head(top_n)[keep].to_csv(os.path.join(outdir, "top_suspicious.csv"), index=False, encoding="utf-8-sig")
    txt = summary(d, top_n)
    open(os.path.join(outdir, "summary.txt"), "w", encoding="utf-8").write(txt)
    plots(d, os.path.join(outdir, "plots"))
    print(txt)
    print("\nТоп-5 подозрительных:")
    print(d.head(5)[["rank", "id", "type", "suspicion", "reasons"]].to_string(index=False))
    return d

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="data/processed/metrics.csv")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--comet", action="store_true")
    a, _ = ap.parse_known_args()
    run(a.inp, a.out, a.top, a.comet)

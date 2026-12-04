import os
import numpy as np
import pandas as pd

OUT = "data/processed"
STATUS_MAP = {"ошибка": "error", "error": "error", "стратегия": "strategy", "strategy": "strategy",
              "спорно": "unclear", "спорный": "unclear", "unclear": "unclear"}

def _norm_status(x):
    return STATUS_MAP.get(str(x).strip().lower(), np.nan) if pd.notna(x) and str(x).strip() else np.nan

def _norm_cat(x):
    return str(x).strip().upper() if pd.notna(x) and str(x).strip() else np.nan

def cohen_kappa(a, b):
    a, b = list(a), list(b)
    n = len(a)
    if n == 0: return float("nan")
    labels = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)

def _read(path):
    if str(path).lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path, sheet_name=0)
    return pd.read_csv(path, encoding="utf-8-sig")

def compare(manual=f"{OUT}/manual_annotation.csv", llm=f"{OUT}/llm_results.csv", sample=f"{OUT}/sample30.csv", outdir=OUT):
    m = _read(manual)
    l = pd.read_csv(llm, encoding="utf-8-sig")
    s = pd.read_csv(sample, encoding="utf-8-sig")[["id", "group", "suspicion"]]
    m["h_cat"] = m["my_category"].map(_norm_cat); m["h_status"] = m["my_status"].map(_norm_status)
    l["l_cat"] = l["category"].map(_norm_cat); l["l_status"] = l["status"].map(_norm_status)
    d = (m[["id", "ru", "en", "h_cat", "my_severity", "h_status", "my_comment"]]
         .merge(l[["id", "l_cat", "severity", "l_status", "explanation"]], on="id", how="left")
         .merge(s, on="id", how="left"))
    d = d.rename(columns={"my_severity": "h_severity", "severity": "l_severity"})
    done = d.dropna(subset=["h_status"])
    both = done.dropna(subset=["l_status"])
    res = {"размечено вручную": int(len(done)), "есть ответ LLM": int(len(both))}
    if len(both):
        res["совпадение статуса (error/strategy/unclear), %"] = round(100 * (both.h_status == both.l_status).mean(), 1)
        res["kappa по статусу"] = round(cohen_kappa(both.h_status, both.l_status), 3)
        cb = both.dropna(subset=["h_cat", "l_cat"])
        if len(cb):
            res["совпадение категории, %"] = round(100 * (cb.h_cat == cb.l_cat).mean(), 1)
            res["kappa по категории"] = round(cohen_kappa(cb.h_cat, cb.l_cat), 3)
        he, le = both.h_status.eq("error"), both.l_status.eq("error")
        tp = int((he & le).sum()); fp = int((~he & le).sum()); fn = int((he & ~le).sum())
        res["LLM vs человек (ошибка): TP/FP/FN"] = f"{tp}/{fp}/{fn}"
        res["LLM precision"] = round(tp / (tp + fp), 2) if tp + fp else float("nan")
        res["LLM recall"] = round(tp / (tp + fn), 2) if tp + fn else float("nan")
    if "group" in done.columns and done["group"].notna().any():
        g = done.assign(is_err=done.h_status.eq("error")).groupby("group")["is_err"].agg(["sum", "count"])
        for grp, row in g.iterrows():
            res[f"ошибок по человеку в группе «{grp}»"] = f"{int(row['sum'])} из {int(row['count'])}"
        if "suspicious" in g.index and g.loc["suspicious", "count"]:
            res["precision автоматического ранжирования (топ)"] = round(g.loc["suspicious", "sum"] / g.loc["suspicious", "count"], 2)
    os.makedirs(outdir, exist_ok=True)
    d.to_csv(os.path.join(outdir, "comparison.csv"), index=False, encoding="utf-8-sig")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        os.makedirs(os.path.join(outdir, "plots"), exist_ok=True)
        cats = sorted(set(done.h_cat.dropna()) | set(both.l_cat.dropna()))
        if cats:
            x = np.arange(len(cats)); w = 0.4
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.bar(x - w / 2, [int((done.h_cat == c).sum()) for c in cats], w, label="вручную")
            ax.bar(x + w / 2, [int((both.l_cat == c).sum()) for c in cats], w, label="LLM")
            ax.set_xticks(x); ax.set_xticklabels(cats); ax.set_ylabel("число сегментов"); ax.legend()
            ax.set_title("Категории: ручная разметка и LLM")
            fig.tight_layout(); fig.savefig(os.path.join(outdir, "plots", "manual_vs_llm.png"), dpi=150); plt.close(fig)
    except Exception as e:
        print("график не построен:", e)
    return d, res

if __name__ == "__main__":
    _, r = compare()
    for k, v in r.items(): print(f"{k}: {v}")

import argparse, glob, json, os, re
import numpy as np
import pandas as pd

OUT = "data/processed"

def select(ranking=f"{OUT}/ranking.csv", n_top=20, n_ctrl=10, seed=42):
    r = pd.read_csv(ranking, encoding="utf-8-sig")
    r = r.sort_values("id").reset_index(drop=True)
    r["ru_prev"] = r["ru"].shift(1).fillna(""); r["ru_next"] = r["ru"].shift(-1).fillna("")
    r["en_prev"] = r["en"].shift(1).fillna(""); r["en_next"] = r["en"].shift(-1).fillna("")
    pool = r[r["type"].isin(["1:1", "2:1", "1:2"])].copy()
    top = pool.sort_values("suspicion", ascending=False).head(n_top).assign(group="suspicious")
    rest = pool.drop(top.index)
    low_half = rest[rest["suspicion"] <= rest["suspicion"].median()]
    ctrl = low_half.sample(n=min(n_ctrl, len(low_half)), random_state=seed).assign(group="control")
    s = pd.concat([top, ctrl]).sort_values("id")
    cols = ["id", "group", "type", "suspicion", "reasons", "ru_prev", "ru", "ru_next", "en_prev", "en", "en_next", "nllb"]
    s[[c for c in cols if c in s.columns]].to_csv(f"{OUT}/sample30.csv", index=False, encoding="utf-8-sig")
    m = s[["id", "group", "ru", "en"]].copy()
    for c in ["my_category", "my_severity", "my_status", "my_comment"]:
        m[c] = ""
    m.to_csv(f"{OUT}/manual_annotation.csv", index=False, encoding="utf-8-sig")
    print(f"Выбрано {len(s)} сегментов: {top.shape[0]} подозрительных + {ctrl.shape[0]} контрольных")
    print(f"Файлы: {OUT}/sample30.csv, {OUT}/manual_annotation.csv (заполните my_* вручную)")
    return s

def seg_block(r):
    return (f"--- id: {r['id']} ---\nКонтекст до (RU): {r['ru_prev']}\nRU: {r['ru']}\nКонтекст после (RU): {r['ru_next']}\n"
            f"Контекст до (EN): {r['en_prev']}\nEN: {r['en']}\nКонтекст после (EN): {r['en_next']}\n")

def make_prompts(sample=f"{OUT}/sample30.csv", batch=10):
    s = pd.read_csv(sample, encoding="utf-8-sig").fillna("")
    cats = "\n".join(f"- {k}: {v}" for k, v in CATS.items())
    prompts = []
    for i in range(0, len(s), batch):
        part = s.iloc[i:i + batch]
        prompts.append(INSTR.format(cats=cats) + "\n".join(seg_block(r) for _, r in part.iterrows()))
    with open(f"{OUT}/llm_prompts.txt", "w", encoding="utf-8") as f:
        for k, p in enumerate(prompts, 1):
            f.write(f"\n\n######## ЛОТ {k} из {len(prompts)} — вставьте целиком в LLM ########\n\n{p}")
    os.makedirs(f"{OUT}/llm_answers", exist_ok=True)
    print(f"Лотов: {len(prompts)}. Файл: {OUT}/llm_prompts.txt")
    print(f"Ответы сохраните как {OUT}/llm_answers/batch1.txt, batch2.txt, ...")
    return prompts

def run_api(prompts, model="claude-sonnet-5-5"):
    import anthropic
    client = anthropic.Anthropic()
    os.makedirs(f"{OUT}/llm_answers", exist_ok=True)
    for k, p in enumerate(prompts, 1):
        msg = client.messages.create(model=model, max_tokens=4000, messages=[{"role": "user", "content": p}])
        txt = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        open(f"{OUT}/llm_answers/batch{k}.txt", "w", encoding="utf-8").write(txt)
        print(f"лот {k} готов")

def parse_json_array(text):
    text = re.sub(r"```(?:json)?", "", text)
    i, j = text.find("["), text.rfind("]")
    if i < 0 or j < 0: raise ValueError("JSON-массив не найден")
    return json.loads(text[i:j + 1])

def import_answers(sample=f"{OUT}/sample30.csv", answers=f"{OUT}/llm_answers"):
    s = pd.read_csv(sample, encoding="utf-8-sig")
    rows, bad = [], []
    for fp in sorted(glob.glob(os.path.join(answers, "*"))):
        try:
            rows += parse_json_array(open(fp, encoding="utf-8").read())
        except Exception as e:
            bad.append((os.path.basename(fp), str(e)))
    for name, err in bad: print(f"! не удалось разобрать {name}: {err}")
    a = pd.DataFrame(rows)
    if a.empty: raise SystemExit("Нет разобранных ответов")
    a = a.drop_duplicates("id", keep="last")
    res = s[["id", "group", "type", "suspicion", "ru", "en"]].merge(a, on="id", how="left")
    res.to_csv(f"{OUT}/llm_results.csv", index=False, encoding="utf-8-sig")
    missing = res["category"].isna().sum()
    print(f"Разобрано ответов: {len(a)} из {len(s)} (нет ответа: {missing})")
    print("Категории:", res["category"].value_counts().to_dict())
    print("Статусы:", res["status"].value_counts().to_dict())
    print("Тяжесть:", res["severity"].value_counts().to_dict())
    print("По группам (доля сегментов с status=error):")
    print(res.assign(is_err=res["status"].eq("error")).groupby("group")["is_err"].mean().round(2).to_string())
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(f"{OUT}/plots", exist_ok=True)
    vc = res["category"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 4)); ax.bar(vc.index, vc.values, color="#4C72B0")
    ax.set_title("Категории проблем по классификации LLM (30 сегментов)"); ax.set_ylabel("число сегментов")
    fig.tight_layout(); fig.savefig(f"{OUT}/plots/llm_categories.png", dpi=150); plt.close(fig)
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["select", "prompts", "import", "api"])
    ap.add_argument("--model", default="claude-sonnet-5-5")
    a, _ = ap.parse_known_args()
    if a.mode == "select": select()
    elif a.mode == "prompts": make_prompts()
    elif a.mode == "import": import_answers()
    elif a.mode == "api": run_api(make_prompts(), a.model)

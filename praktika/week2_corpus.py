import argparse, datetime, hashlib, json, os, re, unicodedata
import numpy as np
import pandas as pd

def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()

def strip_gutenberg(text):
    m = re.search(r"\*\*\* ?START OF.*?\*\*\*", text, flags=re.S)
    if m: text = text[m.end():]
    m = re.search(r"\*\*\* ?END OF", text)
    if m: text = text[:m.start()]
    return text

def extract_between(text, start=None, end=None):
    if start:
        i = text.find(start)
        if i < 0: raise ValueError(f"Начальный маркер не найден: {start!r}")
        text = text[i + len(start):]
    if end:
        j = text.find(end)
        if j < 0: raise ValueError(f"Конечный маркер не найден: {end!r}")
        text = text[:j]
    return text

def clean(text):
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

ROMAN = re.compile(r"^[IVXLC]+\.?$")

def split_paragraphs(text):
    n_blank = text.count("\n\n")
    n_lines = text.count("\n") + 1
    if n_blank >= 0.3 * n_lines:
        paras = [re.sub(r"\s*\n\s*", " ", p).strip() for p in text.split("\n\n")]
    else:
        paras = [p.strip() for p in text.split("\n")]
    return [p for p in paras if p]

ABBR = ["т. е.", "т. д.", "т. п.", "т. к.", "Mr.", "Mrs.", "Dr.", "St.", "Mme.", "M.", "г-жа", "г-н", "тт."]
SENT_END = re.compile(r"(?:(?<=[.!?…][\"»”’)])|(?<=[.!?…]))\s+(?=[\"«“‘—–\-A-ZА-ЯЁ0-9])")

def split_sentences(par):
    p = par
    for a in ABBR:
        p = p.replace(a + " ", a.replace(".", "\u0001") + " ")
    p = re.sub(r"(?<=\b[А-ЯЁ])\.(?=\s+[А-ЯЁ])", "\u0001", p)
    parts = SENT_END.split(p)
    return [s.replace("\u0001", ".").strip() for s in parts if s.strip()]

def segment(text):
    rows, part, par_id = [], 0, 0
    for para in split_paragraphs(clean(text)):
        if ROMAN.match(para):
            part += 1
            continue
        par_id += 1
        for s in split_sentences(para):
            rows.append({"text": s, "par": par_id, "part": part})
    return rows

def labse_embedder():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/LaBSE")
    def embed(texts):
        v = model.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        return np.asarray(v, dtype=np.float32)
    return embed

def _unit(v):
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.maximum(n, 1e-9)

def align_sentences(ru, en, embed, skip=0.5, merge_penalty=0.03):
    n, m = len(ru), len(en)
    R = _unit(embed(ru)); E = _unit(embed(en))
    ru2 = [ru[i] + " " + ru[i + 1] for i in range(n - 1)]
    en2 = [en[j] + " " + en[j + 1] for j in range(m - 1)]
    R2 = _unit(embed(ru2)) if ru2 else np.zeros((0, R.shape[1]))
    E2 = _unit(embed(en2)) if en2 else np.zeros((0, E.shape[1]))
    S11 = R @ E.T
    S21 = R2 @ E.T if len(R2) else None
    S12 = R @ E2.T if len(E2) else None

    INF = 1e18
    D = np.full((n + 1, m + 1), INF); D[0, 0] = 0.0
    B = np.zeros((n + 1, m + 1, 2), dtype=np.int32)
    for i in range(n + 1):
        for j in range(m + 1):
            d = D[i, j]
            if d >= INF: continue
            if i < n and d + skip < D[i + 1, j]:
                D[i + 1, j] = d + skip; B[i + 1, j] = (1, 0)
            if j < m and d + skip < D[i, j + 1]:
                D[i, j + 1] = d + skip; B[i, j + 1] = (0, 1)
            if i < n and j < m:
                c = d + 2 * (1 - S11[i, j])
                if c < D[i + 1, j + 1]:
                    D[i + 1, j + 1] = c; B[i + 1, j + 1] = (1, 1)
            if S21 is not None and i < n - 1 and j < m:
                c = d + 3 * (1 - S21[i, j]) + merge_penalty
                if c < D[i + 2, j + 1]:
                    D[i + 2, j + 1] = c; B[i + 2, j + 1] = (2, 1)
            if S12 is not None and i < n and j < m - 1:
                c = d + 3 * (1 - S12[i, j]) + merge_penalty
                if c < D[i + 1, j + 2]:
                    D[i + 1, j + 2] = c; B[i + 1, j + 2] = (1, 2)
    i, j, links = n, m, []
    while i > 0 or j > 0:
        a, b = B[i, j]
        links.append((i - a, i, j - b, j))
        i, j = i - a, j - b
    links.reverse()
    out = []
    for i0, i1, j0, j1 in links:
        if i1 - i0 == 1 and j1 - j0 == 1: sim = float(S11[i0, j0])
        elif i1 - i0 == 2 and j1 - j0 == 1: sim = float(S21[i0, j0])
        elif i1 - i0 == 1 and j1 - j0 == 2: sim = float(S12[i0, j0])
        else: sim = float("nan")
        out.append({"ru_idx": (i0, i1), "en_idx": (j0, j1), "type": f"{i1-i0}:{j1-j0}", "sim": sim})
    return out

def build_table(ru_rows, en_rows, links, low_sim=0.6):
    recs = []
    for k, L in enumerate(links, start=1):
        i0, i1 = L["ru_idx"]; j0, j1 = L["en_idx"]
        ru_txt = " ".join(r["text"] for r in ru_rows[i0:i1])
        en_txt = " ".join(r["text"] for r in en_rows[j0:j1])
        w_ru, w_en = len(ru_txt.split()), len(en_txt.split())
        ratio = (w_en / w_ru) if w_ru else float("nan")
        src = ru_rows[i0] if i1 > i0 else None
        tgt = en_rows[j0] if j1 > j0 else None
        low = (L["type"] in ("1:0", "0:1")) or (L["sim"] < low_sim if L["sim"] == L["sim"] else True)
        recs.append({
            "id": k, "type": L["type"], "sim": round(L["sim"], 4) if L["sim"] == L["sim"] else None,
            "ru": ru_txt, "en": en_txt, "words_ru": w_ru, "words_en": w_en,
            "len_ratio": round(ratio, 3) if ratio == ratio else None,
            "part": (src or tgt)["part"], "ru_par": src["par"] if src else None,
            "en_par": tgt["par"] if tgt else None, "low_conf": bool(low),
        })
    return pd.DataFrame(recs)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""): h.update(chunk)
    return h.hexdigest()

def write_outputs(df, ru_rows, en_rows, ru_path, en_path, outdir, seed=42):
    os.makedirs(outdir, exist_ok=True)
    aligned = os.path.join(outdir, "aligned.csv")
    df.to_csv(aligned, index=False, encoding="utf-8-sig")
    sample = df.sample(n=min(50, len(df)), random_state=seed).sort_values("id").copy()
    sample["alignment_ok (Y/N)"] = ""
    sample["comment"] = ""
    sample.to_csv(os.path.join(outdir, "check_sample.csv"), index=False, encoding="utf-8-sig")
    card = dict(META)
    card.update({
        "access_date": datetime.date.today().isoformat(),
        "sentences_ru": len(ru_rows), "sentences_en": len(en_rows),
        "aligned_pairs": int(len(df)),
        "pair_types": df["type"].value_counts().to_dict(),
        "low_confidence_pairs": int(df["low_conf"].sum()),
        "mean_sim_1to1": float(df.loc[df["type"] == "1:1", "sim"].mean()),
        "sha256": {"ru.txt": sha256(ru_path), "en.txt": sha256(en_path), "aligned.csv": sha256(aligned)},
        "method": "LaBSE embeddings + dynamic programming (1:1, 2:1, 1:2, 1:0, 0:1)",
    })
    with open(os.path.join(outdir, "corpus_card.json"), "w", encoding="utf-8") as f:
        json.dump(card, f, ensure_ascii=False, indent=2)
    return card

def run(ru_path, en_path, outdir, embed, ru_markers=(None, None), en_markers=(None, None)):
    ru_txt = extract_between(read_text(ru_path), *ru_markers)
    en_txt = extract_between(strip_gutenberg(read_text(en_path)), *en_markers)
    ru_rows, en_rows = segment(ru_txt), segment(en_txt)
    print(f"Предложений: RU={len(ru_rows)}  EN={len(en_rows)}")
    links = align_sentences([r["text"] for r in ru_rows], [r["text"] for r in en_rows], embed)
    df = build_table(ru_rows, en_rows, links)
    card = write_outputs(df, ru_rows, en_rows, ru_path, en_path, outdir)
    print("Типы связей:", card["pair_types"])
    print("Пар с низкой уверенностью:", card["low_confidence_pairs"], "из", card["aligned_pairs"])
    print("Средняя близость (1:1):", round(card["mean_sim_1to1"], 3))
    return df, card

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ru", default="data/raw/ru.txt")
    ap.add_argument("--en", default="data/raw/en.txt")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--en-start", default=None, help="маркер начала рассказа в английском тексте")
    ap.add_argument("--en-end", default=None, help="маркер конца рассказа в английском тексте")
    ap.add_argument("--ru-start", default=None)
    ap.add_argument("--ru-end", default=None)
    a, _ = ap.parse_known_args()
    run(a.ru, a.en, a.out, labse_embedder(),
        ru_markers=(a.ru_start, a.ru_end), en_markers=(a.en_start, a.en_end))

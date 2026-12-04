import argparse
import numpy as np
import pandas as pd

def nllb_translate(texts, batch_size=16, beams=4, model_name="facebook/nllb-200-distilled-600M"):
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name, src_lang="rus_Cyrl")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(dev).eval()
    eng_id = tok.convert_tokens_to_ids("eng_Latn")
    order = np.argsort([len(t) for t in texts])
    out = [None] * len(texts)
    for s in range(0, len(texts), batch_size):
        idx = order[s:s + batch_size]
        batch = [texts[i] for i in idx]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
        with torch.no_grad():
            gen = model.generate(**enc, forced_bos_token_id=eng_id, num_beams=beams, max_new_tokens=256)
        for i, o in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[i] = o
        print(f"  переведено {min(s + batch_size, len(texts))}/{len(texts)}", end="\r")
    print()
    return out

def segment_metrics(hyps, refs):
    import sacrebleu
    chrf, bleu = [], []
    for h, r in zip(hyps, refs):
        if not h or not r:
            chrf.append(np.nan); bleu.append(np.nan); continue
        chrf.append(round(sacrebleu.sentence_chrf(h, [r]).score, 2))
        bleu.append(round(sacrebleu.sentence_bleu(h, [r]).score, 2))
    return chrf, bleu

def cos_rows(A, B):
    A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-9)
    B = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-9)
    return (A * B).sum(axis=1)

def run(inp, out, translate=nllb_translate, embed=None):
    df = pd.read_csv(inp, encoding="utf-8-sig")
    df["ru"] = df["ru"].fillna(""); df["en"] = df["en"].fillna("")
    has_ru = df["ru"].str.len() > 0
    nllb = [""] * len(df)
    tr = translate(df.loc[has_ru, "ru"].tolist())
    for i, t in zip(df.index[has_ru], tr): nllb[i] = t
    df["nllb"] = nllb
    df["chrF"], df["BLEU"] = segment_metrics(df["nllb"], df["en"])
    if embed is None:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer("sentence-transformers/LaBSE")
        embed = lambda t: m.encode(t, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    ok = has_ru & (df["en"].str.len() > 0)
    df["labse_sim"] = np.nan; df["labse_nllb_vs_en"] = np.nan
    if ok.any():
        er, ee, en_ = embed(df.loc[ok, "ru"].tolist()), embed(df.loc[ok, "en"].tolist()), embed(df.loc[ok, "nllb"].tolist())
        df.loc[ok, "labse_sim"] = cos_rows(np.asarray(er), np.asarray(ee)).round(4)
        df.loc[ok, "labse_nllb_vs_en"] = cos_rows(np.asarray(en_), np.asarray(ee)).round(4)
    cols = [c for c in ["id", "type", "ru", "en", "nllb", "chrF", "BLEU", "labse_sim", "labse_nllb_vs_en",
                        "words_ru", "words_en", "len_ratio", "part", "low_conf"] if c in df.columns]
    df[cols].to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Сегментов: {len(df)}; средний chrF={df['chrF'].mean():.1f}; средний BLEU={df['BLEU'].mean():.1f}; "
          f"средний LaBSE(ru,en)={df['labse_sim'].mean():.3f}")
    print("Сегменты с наименьшей близостью LaBSE (кандидаты на проверку):")
    print(df.nsmallest(5, "labse_sim")[["id", "type", "labse_sim", "chrF"]].to_string(index=False))
    return df

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="data/processed/aligned.csv")
    ap.add_argument("--out", default="data/processed/metrics.csv")
    a, _ = ap.parse_known_args()
    run(a.inp, a.out)

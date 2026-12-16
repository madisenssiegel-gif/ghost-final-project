"""
JWA Mini Discovery Assistant — quick class-project MVP
Corpus CSV required beside this script: JWA_source_corpus.csv
Expected columns: source_id,title,url,full_text

Usage:
  pip install pandas scikit-learn openai
  python jwa_prototype.py
  python jwa_prototype.py --question "What role did Gloria Steinem play?"
  OPENAI_API_KEY=... python jwa_prototype.py --question "..." --llm

Without --llm, this performs and displays retrieval only. Paste the retrieved passages
into your chosen chat model with the project answer prompt. This hybrid mode is still
a valid prototype, but describe it honestly in the report.
"""
import argparse, os, textwrap
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CSV_PATH = "JWA_source_corpus.csv"
TOP_K = 4

SYSTEM_PROMPT = """You are a Jewish Women’s Archive (JWA) discovery assistant.
Answer ONLY from the supplied retrieved JWA excerpts. Do not use outside knowledge.
Cite each factual claim with source title and URL. Distinguish source facts from your
own synthesis or interpretation. If the excerpts do not support an answer, say so.
Avoid treating Jewish women, Judaism, or feminism as monolithic. Preserve nuance,
especially where sources disagree or describe personal viewpoints. Give a concise
answer, then 1-2 specific further-discovery suggestions grounded in the excerpts.
Do not reproduce long passages verbatim."""

def load_corpus(path):
    df = pd.read_csv(path).fillna("")
    required = {"source_id", "title", "url", "full_text"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")
    df = df[df.full_text.astype(str).str.strip().ne("")].copy()
    df["doc_text"] = (df.title.astype(str) + "\n" + df.full_text.astype(str))
    return df.reset_index(drop=True)

def retrieve(question, df, vectorizer, matrix, k=TOP_K):
    qv = vectorizer.transform([question])
    scores = cosine_similarity(qv, matrix).ravel()
    ranked = scores.argsort()[::-1][:k]
    return [(int(i), float(scores[i])) for i in ranked if scores[i] > 0]

def passage_for(row, score):
    # Simple baseline: use whole source text (corpus is small); clip for model context.
    text = str(row.full_text)
    if len(text) > 7000:
        text = text[:7000] + "\n[Excerpt clipped for prototype]"
    return f"""SOURCE: {row.title} | ID: {row.source_id}
URL: {row.url} | Retrieval similarity: {score:.3f}
TEXT:
{text}"""

def answer_with_openai(question, passages):
    try:
        from openai import OpenAI
    except ImportError:
        raise SystemExit("Install the OpenAI package: pip install openai")
    client = OpenAI()
    user = "QUESTION:\n" + question + "\n\nRETRIEVED SOURCES:\n" + "\n\n---\n\n".join(passages)
    resp = client.responses.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        input=[{"role":"system","content":SYSTEM_PROMPT},
               {"role":"user","content":user}]
    )
    return resp.output_text

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", help="Run one question")
    ap.add_argument("--llm", action="store_true", help="Generate answer using OpenAI API")
    ap.add_argument("--top-k", type=int, default=TOP_K)
    args = ap.parse_args()

    df = load_corpus(CSV_PATH)
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1,2), sublinear_tf=True)
    matrix = vectorizer.fit_transform(df.doc_text.tolist())
    questions = [args.question] if args.question else [
        "What role did Gloria Steinem play in the feminist movement?",
        "What role did Bella Abzug play in the feminist movement, and how did her work connect women’s rights with peace activism?",
        "How did Gloria Steinem and Bella Abzug contribute to second-wave feminism in different ways?",
        "What role did Jewish women play in the development of the American feminist movement, from suffrage to second-wave feminism?",
        "Why were some Jewish women drawn to feminism, and how did experiences of antisemitism or being outsiders shape their activism?",
        "How does the JWA blog post “Are Hanukkah pajamas kosher?” use humor and personal experience to explore Jewish identity, tradition, and belonging?",
        "Was the feminist movement unified in its views on Jewish identity, antisemitism, and women’s equality? What tensions or disagreements appear in the archive?",
        "How have women rabbis helped expand women’s roles in Jewish religious life, and what challenges to equality remain?"
    ]

    out = []
    for n, q in enumerate(questions, 1):
        results = retrieve(q, df, vectorizer, matrix, args.top_k)
        passages = [passage_for(df.iloc[i], s) for i, s in results]
        block = f"\n{'='*80}\nTEST {n}: {q}\n{'='*80}\n"
        block += "\nRETRIEVED SOURCES:\n" + "\n\n---\n\n".join(passages)
        if args.llm:
            block += "\n\nGENERATED ANSWER:\n" + answer_with_openai(q, passages)
        out.append(block)
        print(block)

    with open("prototype_run_output.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("\nSaved run to prototype_run_output.txt")

if __name__ == "__main__":
    main()

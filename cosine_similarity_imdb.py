# Laborator 05 - SDR
# Recomandari content-based cu cosine similarity pe datasetul imdb_top_1000.csv
# Am folosit coloana Overview (descrierea filmului) ca text pentru fiecare item.

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_FILE = "imdb_top_1000.csv"

try:
    import nltk
    from nltk.stem import WordNetLemmatizer

    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    lemmatizer = WordNetLemmatizer()
    lemmatizer.lemmatize("test")
except Exception:
    lemmatizer = None


def preprocess(text):
    # litere mici
    text = text.lower()
    # scot cifrele si caracterele speciale
    text = re.sub(r"[^a-z\s]", " ", text)
    # scot stopwords (si cuvintele de o litera)
    tokens = [t for t in text.split() if len(t) > 1 and t not in ENGLISH_STOP_WORDS]
    # lematizare, ex: years -> year
    if lemmatizer is not None:
        tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)

def cosine_manual(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    # verific formula pe exemplul din slide-uri, trebuie sa dea 0.75
    a = np.array([1, 1, 1, 0, 1])
    b = np.array([1, 1, 0, 1, 1])
    print(f"Exemplu din curs: sim = {cosine_manual(a, b):.2f}\n")

    # citire dataset
    df = pd.read_csv(DATA_FILE)
    df["label"] = df["Series_Title"] + " (" + df["Released_Year"].astype(str) + ")"
    print(f"Numar filme: {len(df)}")
    print(f"Overview inainte: {df['Overview'][0]!r}")

    df["clean_overview"] = df["Overview"].fillna("").map(preprocess)
    print(f"Overview dupa:    {df['clean_overview'][0]!r}")
    print(f"Lematizare: {'da' if lemmatizer else 'nu (lipseste nltk)'}\n")

    # TF-IDF
    tfidf = TfidfVectorizer()
    response = tfidf.fit_transform(df["clean_overview"])

    print("tfidf.get_feature_names_out():", tfidf.get_feature_names_out())
    print("len(tfidf.vocabulary_):", len(tfidf.vocabulary_))
    print("primele 10 din vocabulary_:", dict(list(tfidf.vocabulary_.items())[:10]))
    print("dimensiune matrice tf-idf:", response.shape, "\n")

    # matricea de similaritate (1000 x 1000)
    sim = cosine_similarity(response)
    print("cosine_similarity(response):", sim.shape)
    with pd.option_context("display.width", 200):
        print(pd.DataFrame(sim[:6, :6], index=df["Series_Title"][:6].str[:28],
                           columns=range(6)).round(4))

    # salvez toata matricea in csv
    pd.DataFrame(sim, index=df["label"], columns=df["label"]).round(4).to_csv(
        "similarity_matrix_imdb.csv", encoding="utf-8")
    print("\nMatricea completa e salvata in similarity_matrix_imdb.csv\n")

    # caut perechile cu scorul cel mai mare
    # iau doar partea de deasupra diagonalei ca sa nu am perechi duble sau filmul cu el insusi
    iu = np.triu_indices_from(sim, k=1)
    order = np.argsort(sim[iu])[::-1][:10]
    print("Top 10 perechi de filme asemanatoare:")
    for rank, o in enumerate(order, 1):
        i, j = iu[0][o], iu[1][o]
        print(f"{rank:2}. {sim[i, j]:.4f}  {df['label'][i]}  <->  {df['label'][j]}")

    # prima pereche din top, o verific si cu formula de mana
    i, j = iu[0][order[0]], iu[1][order[0]]
    v_i, v_j = response[i].toarray()[0], response[j].toarray()[0]
    print(f"\nCea mai asemanatoare pereche: {df['label'][i]}  <->  {df['label'][j]}")
    print(f"  scor sklearn:  {sim[i, j]:.4f}")
    print(f"  scor de mana:  {cosine_manual(v_i, v_j):.4f}")
    common = sorted(set(df['clean_overview'][i].split()) & set(df['clean_overview'][j].split()))
    print(f"  cuvinte comune: {common}")
    print(f"  Overview 1: {df['Overview'][i]}")
    print(f"  Overview 2: {df['Overview'][j]}")


if __name__ == "__main__":
    main()

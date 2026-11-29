# Laborator 05 - Recomandari content-based folosind cosine similarity

Calculez cat de asemanatoare sunt filmele intre ele pe baza descrierii lor,
folosind TF-IDF si cosine similarity.

## Fisiere

- `cosine_similarity_imdb.py` - codul
- `imdb_top_1000.csv` - datasetul
- `similarity_matrix_imdb.csv` - matricea de similaritate (se genereaza la rulare)

## Rulare

```
pip install numpy pandas scikit-learn nltk
python cosine_similarity_imdb.py
```

## Dataset

Am folosit datasetul IMDB Top 1000, care are 1000 de filme. Ca text am luat
coloana `Overview`, adica descrierea scurta a fiecarui film.

## Ce face codul

Am pornit de la tutorialul de pe Moodle si l-am adaptat pe filme.

1. Preprocesare pe `Overview`:
   - trec totul in litere mici
   - scot cifrele si caracterele speciale
   - scot stopwords
   - fac lematizare cu nltk (de ex. "years" devine "year")
2. TF-IDF cu `TfidfVectorizer`, ca in tutorial (vocabular de 4902 cuvinte)
3. Matricea de similaritate cu `cosine_similarity(response)`

Am verificat si formula din curs, `sim = A.B / (|A| * |B|)`. Pe exemplul din
slide-uri da 0.75, iar pentru perechea de mai jos am calculat scorul si de mana
si da la fel ca sklearn (0.5467).

## Matricea de similaritate

Matricea are 1000 x 1000 (fiecare film cu fiecare film) si e salvata in
`similarity_matrix_imdb.csv`. La rulare scriptul afiseaza o bucata din ea si
top 10 perechi de filme asemanatoare:

| Nr. | Scor   | Film 1                                 | Film 2                            |
|-----|--------|----------------------------------------|-----------------------------------|
| 1   | 0.5467 | Hotaru no haka (1988)                  | Empire of the Sun (1987)          |
| 2   | 0.5023 | The Girl with the Dragon Tattoo (2011) | Man som hatar kvinnor (2009)      |
| 3   | 0.4983 | The Innocents (1961)                   | The Others (2001)                 |
| 4   | 0.4847 | The Departed (2006)                    | Mou gaan dou (2002)               |
| 5   | 0.4485 | Ferris Bueller's Day Off (1986)        | Dazed and Confused (1993)         |
| 6   | 0.4116 | The Hobbit: The Desolation of Smaug    | The Hobbit: An Unexpected Journey |
| 7   | 0.3835 | Toy Story 2 (1999)                     | Toy Story 4 (2019)                |
| 8   | 0.3821 | Avengers: Endgame (2019)               | Avengers: Infinity War (2018)     |
| 9   | 0.3746 | The Great Escape (1963)                | Stalag 17 (1953)                  |
| 10  | 0.3668 | The Pianist (2002)                     | Hotaru no haka (1988)             |

## Doua filme asemanatoare

**Hotaru no haka (Grave of the Fireflies, 1988)** si **Empire of the Sun (1987)**,
scor **0.5467** (cel mai mare din toata matricea).

- Overview 1: "A young boy and his little sister struggle to survive in Japan
  during World War II."
- Overview 2: "A young English boy struggles to survive under Japanese
  occupation during World War II."

Cuvinte comune dupa preprocesare: young, boy, struggle, survive, war, world, ii.

Perechea are sens pentru ca ambele filme sunt despre un baiat care incearca sa
supravietuiasca in al doilea razboi mondial, in contextul razboiului cu Japonia.
Datorita lematizarii, "struggle" si "struggles" sunt luate ca acelasi cuvant.

Alte perechi bune din top 10:

- The Girl with the Dragon Tattoo si Man som hatar kvinnor (0.5023) - aceeasi
  poveste, varianta americana si cea suedeza
- The Departed si Mou gaan dou (0.4847) - The Departed e remake-ul lui
  Mou gaan dou
- cele doua filme The Hobbit (0.4116)
- Avengers: Endgame si Avengers: Infinity War (0.3821)

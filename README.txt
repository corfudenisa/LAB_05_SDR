Laborator 05 - Cosine similarity

Fisiere:
- cosine_similarity_imdb.py - codul
- imdb_top_1000.csv - datasetul
- similarity_matrix_imdb.csv - matricea de similaritate (se genereaza cand rulez scriptul)

Rulare: python cosine_similarity_imdb.py
Am nevoie de numpy, pandas, scikit-learn si nltk (pentru lematizare).

Dataset
Am folosit datasetul IMDB Top 1000, are 1000 de filme. Ca text am luat coloana
Overview, care e descrierea scurta a fiecarui film.

Ce face codul
Am pornit de la tutorialul de pe Moodle si l-am adaptat pe filme. Mai intai fac
preprocesarea pe Overview: trec totul in litere mici, scot cifrele si caracterele
speciale, scot stopwords si fac lematizare cu nltk (de ex. "years" devine "year").
Dupa aia folosesc TfidfVectorizer ca in tutorial (vocabularul are 4902 cuvinte) si
calculez matricea cu cosine_similarity.

Am verificat si formula din curs, sim = A.B / (|A| * |B|): pe exemplul din slide-uri
da 0.75. Pentru perechea de mai jos am calculat scorul si de mana si da la fel ca
sklearn.

Matricea de similaritate
Matricea are 1000 x 1000 (fiecare film cu fiecare film) si e salvata in
similarity_matrix_imdb.csv. Scriptul afiseaza si o bucata din ea si top 10 perechi.

Doua filme asemanatoare
Hotaru no haka (Grave of the Fireflies, 1988) si Empire of the Sun (1987),
scor 0.5467, cel mai mare din toata matricea.

Overview 1: "A young boy and his little sister struggle to survive in Japan during
World War II."
Overview 2: "A young English boy struggles to survive under Japanese occupation
during World War II."

Cuvinte comune dupa preprocesare: young, boy, struggle, survive, war, world, ii.
Perechea are sens pentru ca ambele filme sunt despre un baiat care incearca sa
supravietuiasca in al doilea razboi mondial, in contextul razboiului cu Japonia.
Datorita lematizarii "struggle" si "struggles" sunt luate ca acelasi cuvant.

Alte perechi bune din top 10:
- The Girl with the Dragon Tattoo (2011) si Man som hatar kvinnor (2009) - 0.5023,
  e aceeasi poveste, varianta americana si cea suedeza
- The Departed (2006) si Mou gaan dou (2002) - 0.4847, The Departed e remake
- cele doua filme The Hobbit - 0.4116
- Avengers: Endgame si Avengers: Infinity War - 0.3821

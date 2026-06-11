# Qdrant Image Search - Dataset priprema

Ovaj deo projekta priprema dataset za osnovnu funkcionalnost pretrage slicnih slika.

Koristi se STL-10 dataset. U osnovnoj verziji koristi se 1000 slika:
- 10 klasa
- 100 slika po klasi

## Struktura

scripts/prepare_dataset.py - skripta za skidanje i pripremu dataseta  
data/metadata.csv - glavni metadata fajl  
data/metadata_sample.csv - mali test metadata fajl  
docs/podaci.md - opis podataka  

Slike se generisu lokalno u folderu:

data/images/stl10/

Taj folder se ne cuva na Git-u zato sto sadrzi slike.

## Pokretanje

Prvo napraviti virtuelno okruzenje:

py -m venv .venv

Zatim instalirati pakete:

.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Zatim pokrenuti pripremu dataseta:

.\.venv\Scripts\python.exe scripts\prepare_dataset.py

Nakon toga treba da postoje:

data/images/stl10/
data/metadata.csv
data/metadata_sample.csv

## Najvaznije kolone u metadata.csv

id - jedinstveni identifikator slike  
image_path - relativna putanja do slike  
label - klasa slike  

Ove kolone koriste naredni delovi projekta:
- izdvajanje embedding vektora
- upis embeddinga i metapodataka u Qdrant
- pretraga najslicnijih slika

## Generisanje embedding vektora

Ovaj deo projekta koristi pretrained CLIP model `openai/clip-vit-base-patch32` za izdvajanje image embeddinga. Model se ne trenira, vec se koristi samo za feature extraction. Embedding vektori se L2 normalizuju jer je planirano da Qdrant koristi cosine similarity.

Instalacija zavisnosti:

```bash
pip install -r requirements.txt
```

Pokretanje pipeline-a:

```bash
python src/generate_embeddings.py --metadata data/metadata.csv --images-root data/images --output-dir data/embeddings
```

Provera rezultata:

```bash
python src/check_embeddings.py --embeddings data/embeddings/embeddings.npy --metadata data/embeddings/embeddings_metadata.csv
```

Pipeline pravi sledece fajlove:

- `data/embeddings/embeddings.npy` - numpy matrica oblika `(N, D)`, gde je `N` broj uspesno obradjenih slika, a `D` dimenzija embeddinga.
- `data/embeddings/embeddings_metadata.csv` - veze izmedju `id`, `image_path`, `label`, `embedding_index` i `status`.
- `data/embeddings/embedding_config.json` - konfiguracija modela, dimenzija embeddinga, metrika i vreme kreiranja.

Za default CLIP ViT-B/32 model ocekuje se embedding dimenzija `512`.

Za trenutni STL-10 subset pipeline je proveren na `1000` slika:

- uspesno generisanih embeddinga: `1000`
- preskocenih slika: `0`
- dimenzija embeddinga: `512`
- prosecna L2 norma embeddinga: `1.000000`

Primer ucitavanja za Qdrant deo:

```python
import numpy as np
import pandas as pd

embeddings = np.load("data/embeddings/embeddings.npy")
metadata = pd.read_csv("data/embeddings/embeddings_metadata.csv")
metadata = metadata[metadata["status"] == "ok"]

for _, row in metadata.iterrows():
    vector = embeddings[int(row["embedding_index"])]
    payload = {
        "id": row["id"],
        "image_path": row["image_path"],
        "label": row["label"],
    }
```

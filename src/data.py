"""Téléchargement et préparation des données : python -m src.data

Notes et fiches : https://www.kaggle.com/datasets/titouann/letterboxd-140m-movies-ratings-2026
Affiches : https://www.kaggle.com/datasets/alanvourch/tmdb-movies-daily-updates
Titres français : https://www.wikidata.org
"""

import io
import time
import urllib.parse
import urllib.request
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import scipy.sparse as sp

from src.model import MOVIES

# Versions fixées : tout le monde part des mêmes fichiers.
RATINGS = "titouann/letterboxd-140m-movies-ratings-2026/versions/2"
TMDB = "alanvourch/tmdb-movies-daily-updates/versions/1099"
LIKES = "data/likes.npz"
MIN_RATING = 4.0  # un film est « aimé » à partir de 4 étoiles sur 5
MIN_LIKES = 500  # en dessous, trop peu d'avis pour comparer deux films
MIN_MOVIES = 10  # films aimés par personne
MIN_RUNTIME = 60  # écarte les courts métrages et les clips


def pick_films(films: pd.DataFrame) -> pd.DataFrame:
    films = films[films["runtime_minutes"] >= MIN_RUNTIME].copy()
    films["title"] = films["title"].str.replace(r"\s*\(\d{4}\)$", "", regex=True)
    films["director"] = [
        ", ".join(person["name"] for person in people[:2]) if people is not None else ""
        for people in films["directors"]
    ]
    films["genres"] = [list(genres) if genres is not None else [] for genres in films["genres"]]
    films["countries"] = [list(c) if c is not None else [] for c in films["countries"]]
    columns = ["film_slug", "title", "year", "director", "genres", "countries"]
    return films[[*columns, "runtime_minutes", "imdb_id", "tmdb_id"]]


def load_likes(path: str, films: pd.DataFrame) -> tuple[sp.csr_matrix, pd.DataFrame]:
    """Une ligne par personne, une colonne par film, 1 si le film est aimé."""
    table = pq.read_table(path, read_dictionary=["film_slug"])
    table = table.filter(pc.greater_equal(table["rating"], MIN_RATING)).unify_dictionaries()
    slugs = table["film_slug"].combine_chunks()
    slugs = slugs.chunk(0) if hasattr(slugs, "chunk") else slugs
    codes = slugs.indices.to_numpy(zero_copy_only=False)
    names = pd.Index(slugs.dictionary.to_pylist())
    people = table["user_id"].to_numpy()

    likes = pd.Series(np.bincount(codes, minlength=len(names)), index=names)
    films = films.assign(likes=films["film_slug"].map(likes).fillna(0).astype(int))
    films = films[films["likes"] >= MIN_LIKES].sort_values("likes", ascending=False)
    films = films.reset_index(drop=True)
    columns = pd.Index(films["film_slug"]).get_indexer(names)[codes]
    kept = columns >= 0
    ones = np.ones(kept.sum(), dtype=np.float32)
    shape = (int(people.max()) + 1, len(films))
    matrix = sp.csr_matrix((ones, (people[kept], columns[kept])), shape=shape)
    return matrix[matrix.getnnz(axis=1) >= MIN_MOVIES], films


def french_titles(imdb_ids: list[str]) -> dict[str, str]:
    """Titres français de Wikidata, demandés par lots."""
    titles: dict[str, str] = {}
    for start in range(0, len(imdb_ids), 400):
        ids = " ".join(f'"{imdb_id}"' for imdb_id in imdb_ids[start : start + 400])
        query = (
            f"SELECT ?id ?title WHERE {{ VALUES ?id {{ {ids} }} ?film wdt:P345 ?id; "
            'rdfs:label ?title. FILTER(LANG(?title) = "fr") }'
        )
        request = urllib.request.Request(
            "https://query.wikidata.org/sparql",
            data=urllib.parse.urlencode({"query": query}).encode(),
            headers={"Accept": "text/csv", "User-Agent": "movie-titles-script"},
        )
        with urllib.request.urlopen(request, timeout=60) as answer:
            found = pd.read_csv(io.BytesIO(answer.read()))
        titles.update(zip(found["id"], found["title"], strict=True))
        time.sleep(1)
    return titles


def main() -> None:
    ratings = Path(kagglehub.dataset_download(RATINGS))
    tmdb = Path(kagglehub.dataset_download(TMDB))
    films = pick_films(pd.read_parquet(ratings / "films.parquet"))
    likes, films = load_likes(str(ratings / "ratings.parquet"), films)
    posters = pd.read_csv(tmdb / "TMDB_all_movies.csv", usecols=["id", "poster_path"])
    posters = posters.dropna().drop_duplicates("id").set_index("id")["poster_path"]
    films["poster"] = films["tmdb_id"].map(posters)
    films["original_title"] = films["title"]
    french = films["imdb_id"].map(french_titles(films["imdb_id"].dropna().tolist()))
    films["title"] = french.fillna(films["title"])
    sp.save_npz(LIKES, likes)
    films.to_parquet(MOVIES, index=False)
    print(f"{likes.nnz} films aimés, {likes.shape[0]} personnes, {len(films)} films")


if __name__ == "__main__":
    main()

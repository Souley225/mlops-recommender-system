"""API : uvicorn src.api:app"""

from functools import lru_cache

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.model import Recommender

app = FastAPI(title="Recommandation de films")


class Request(BaseModel):
    liked: list[int] = Field(min_length=1, max_length=100, description="Identifiants TMDB")
    count: int = Field(10, ge=1, le=50)


class Movie(BaseModel):
    tmdb_id: int
    title: str
    year: int
    director: str


class Advice(Movie):
    because: dict[int, float] = Field(description="Part du score due à chaque film aimé")


@lru_cache
def load_recommender() -> Recommender:
    return Recommender.load()


@app.get("/health")
def health() -> dict[str, str]:
    load_recommender()
    return {"status": "ok"}


@app.get("/movies")
def search(title: str = Query(min_length=2), count: int = Query(10, ge=1, le=50)) -> list[Movie]:
    movies = load_recommender().movies
    found = movies["title"].str.contains(title, case=False, regex=False)
    found |= movies["original_title"].str.contains(title, case=False, regex=False)
    return [Movie(**row) for row in movies[found].head(count).to_dict("records")]


@app.post("/recommend")
def recommend(request: Request) -> list[Advice]:
    recommender = load_recommender()
    ids = recommender.movies["tmdb_id"]
    liked = ids.index[ids.isin(request.liked)].tolist()
    if not liked:
        raise HTTPException(404, "Aucun de ces films n'est dans le catalogue.")
    advice = recommender.recommend(liked, count=request.count)
    return [
        Advice(**{**row, "because": {int(ids[m]): share for m, share in row["because"].items()}})
        for row in advice.to_dict("records")
    ]

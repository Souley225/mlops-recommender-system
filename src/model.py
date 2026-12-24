"""Recommandation de films à partir de quelques films aimés, avec l'explication."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.sparse as sp

WEIGHTS = "models/weights.npz"
MOVIES = "models/movies.parquet"
RESULTS = Path("reports/results.json")


def common_likes(likes: sp.csr_matrix, batch: int = 20_000) -> npt.NDArray[np.float64]:
    """Nombre de personnes qui aiment à la fois le film i et le film j."""
    total = np.zeros((likes.shape[1], likes.shape[1]), dtype=np.float64)
    for start in range(0, likes.shape[0], batch):
        part = likes[start : start + batch]
        total += (part.T @ part).toarray()
    return total


def fit_ease(
    common: npt.NDArray[np.float64], regularization: float, hidden_share: float
) -> npt.NDArray[np.float32]:
    """Poids entre films : une régression linéaire à solution directe.

    weights[i, j] est ce qu'aimer le film i ajoute au score du film j. Le modèle s'entraîne
    comme si une part des films aimés de chaque personne était cachée, car un visiteur n'en
    donne que quelques-uns (EASE, Steck 2019, et sa variante EDLAE, Steck 2020).
    """
    penalty = regularization + hidden_share / (1 - hidden_share) * np.diag(common)
    inverse = np.linalg.inv(common + np.diag(penalty))
    weights = -inverse / np.diag(inverse)
    np.fill_diagonal(weights, 0)
    return weights.astype(np.float32)


def keep_strongest(weights: npt.NDArray[np.float32], per_movie: int) -> sp.csr_matrix:
    """Garde les liens positifs les plus forts qui partent de chaque film."""
    top = np.argpartition(-weights, per_movie, axis=1)[:, :per_movie]
    values = np.take_along_axis(weights, top, axis=1)
    rows = np.repeat(np.arange(len(weights)), per_movie)
    kept = sp.csr_matrix((values.ravel(), (rows, top.ravel())), shape=weights.shape)
    kept.data[kept.data < 0] = 0
    kept.eliminate_zeros()
    return kept


@dataclass
class Recommender:
    weights: sp.csr_matrix
    movies: pd.DataFrame

    @classmethod
    def load(cls) -> "Recommender":
        return cls(sp.load_npz(WEIGHTS), pd.read_parquet(MOVIES))

    def recommend(
        self, liked: list[int], allowed: npt.NDArray[np.bool_] | None = None, count: int = 12
    ) -> pd.DataFrame:
        """Films conseillés. « because » donne la part du score due à chaque film aimé."""
        scores = self.scores(liked)
        best = self.best(scores, allowed, count)
        reasons = self.reasons(liked, best)
        return self.movies.iloc[best].assign(score=scores[best], because=reasons)

    def recommend_for_two(
        self,
        first: list[int],
        second: list[int],
        allowed: npt.NDArray[np.bool_] | None = None,
        count: int = 12,
    ) -> pd.DataFrame:
        """Films qui plaisent aux deux : le moins convaincu des deux décide du classement."""
        pair = [self.scores(liked) for liked in (first, second)]
        scores = np.minimum(*(score / (score.max() or 1) for score in pair))
        scores[[*first, *second]] = 0
        best = self.best(scores, allowed, count)
        return self.movies.iloc[best].assign(
            score=scores[best],
            because=self.reasons(first, best),
            because_second=self.reasons(second, best),
        )

    def scores(self, liked: list[int]) -> npt.NDArray[np.float32]:
        scores = np.asarray(self.weights[liked].sum(axis=0)).ravel()
        scores[liked] = 0
        return scores

    @staticmethod
    def best(
        scores: npt.NDArray[np.float32], allowed: npt.NDArray[np.bool_] | None, count: int
    ) -> npt.NDArray[np.int64]:
        kept = scores if allowed is None else np.where(allowed, scores, 0)
        best = np.argsort(-kept, kind="stable")[:count]
        return best[kept[best] > 0]

    def reasons(self, liked: list[int], best: npt.NDArray[np.int64]) -> list[dict[int, float]]:
        links = self.weights[liked][:, best].toarray()
        return [
            {movie: float(share) for movie, share in zip(liked, shares, strict=True) if share > 0}
            for shares in (links / links.sum(axis=0)).T
        ]

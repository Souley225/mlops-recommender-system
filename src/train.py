"""Entraînement et test sur des personnes jamais vues : python -m src.train"""

import json

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from src.data import LIKES
from src.model import RESULTS, WEIGHTS, common_likes, fit_ease, keep_strongest

REGULARIZATION = 1000.0
HIDDEN_SHARE = 0.9
LINKS_PER_MOVIE = 200
TEST_PEOPLE = 10_000
KNOWN_MOVIES = 5  # films donnés au modèle, comme une personne qui essaie le site
TOP = 10


def hide(likes: sp.csr_matrix, seed: int = 0) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Garde quelques films aimés par personne. Les autres sont à deviner."""
    rng = np.random.default_rng(seed)
    known = [
        rng.choice(likes.indices[start:end], KNOWN_MOVIES, replace=False)
        for start, end in zip(likes.indptr, likes.indptr[1:], strict=False)
    ]
    rows = np.repeat(np.arange(likes.shape[0]), KNOWN_MOVIES)
    ones = np.ones(len(rows), dtype=np.float32)
    shown = sp.csr_matrix((ones, (rows, np.concatenate(known))), shape=likes.shape)
    hidden = (likes - shown).tocsr()
    hidden.eliminate_zeros()
    return shown, hidden


def evaluate(
    scores: npt.NDArray[np.float64], known: sp.csr_matrix, hidden: sp.csr_matrix
) -> dict[str, float]:
    scores = np.where(known.toarray() > 0, -np.inf, scores)
    top = np.argpartition(-scores, TOP, axis=1)[:, :TOP]
    found = np.take_along_axis(hidden.toarray(), top, axis=1)
    return {
        "precision": round(float(found.mean()), 4),
        "at_least_one": round(float((found.sum(axis=1) > 0).mean()), 4),
        "movies_shown": len(np.unique(top)),
    }


def fit(common: npt.NDArray[np.float64]) -> sp.csr_matrix:
    return keep_strongest(fit_ease(common, REGULARIZATION, HIDDEN_SHARE), LINKS_PER_MOVIE)


def main() -> None:
    likes = sp.load_npz(LIKES).tocsr()
    people = np.random.default_rng(0).permutation(likes.shape[0])
    test, train = likes[people[:TEST_PEOPLE]], likes[people[TEST_PEOPLE:]]
    known, hidden = hide(test)

    common = common_likes(train)
    popularity = np.broadcast_to(np.diag(common), known.shape)
    results = {
        "people": likes.shape[0],
        "movies": likes.shape[1],
        "likes": int(likes.nnz),
        "test_people": TEST_PEOPLE,
        "known_movies": KNOWN_MOVIES,
        "popular": evaluate(popularity, known, hidden),
        "model": evaluate((known @ fit(common)).toarray(), known, hidden),
    }
    RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))

    # Le modèle publié apprend sur tout le monde, avec les réglages testés ci-dessus.
    sp.save_npz(WEIGHTS, fit(common + common_likes(test)))


if __name__ == "__main__":
    main()

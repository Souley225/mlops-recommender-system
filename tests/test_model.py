import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from src.data import pick_films
from src.model import Recommender, common_likes, fit_ease, keep_strongest
from src.train import evaluate, hide

# Films 0 à 2 aimés par un groupe, films 3 à 5 par un autre.
LIKES = sp.csr_matrix(np.array([[1, 1, 1, 0, 0, 0]] * 8 + [[0, 0, 0, 1, 1, 1]] * 6, dtype=float))


@pytest.fixture
def recommender() -> Recommender:
    weights = keep_strongest(fit_ease(common_likes(LIKES), 1.0, 0.5), 3)
    return Recommender(weights, pd.DataFrame({"title": list("abcdef")}))


def test_common_likes_counts_people_whatever_the_batch():
    assert common_likes(LIKES, batch=5)[0, 1] == 8
    assert common_likes(LIKES, batch=5)[0, 3] == 0


def test_recommends_movies_from_the_same_group(recommender):
    assert set(recommender.recommend([0]).index) == {1, 2}
    assert set(recommender.recommend([4]).index) == {3, 5}


def test_never_recommends_liked_or_filtered_movies(recommender):
    allowed = np.array([True, False, True, True, True, True])
    assert list(recommender.recommend([0], allowed).index) == [2]
    assert recommender.recommend([0, 1, 2]).empty


def test_a_film_for_two_must_suit_both():
    likes = sp.csr_matrix(np.array([[1, 0, 1, 1], [0, 1, 1, 0], [1, 0, 1, 1]] * 5, dtype=float))
    weights = keep_strongest(fit_ease(common_likes(likes), 1.0, 0.5), 3)
    recommender = Recommender(weights, pd.DataFrame({"title": list("abcd")}))
    assert list(recommender.recommend_for_two([0], [1]).index) == [2]


def test_reasons_sum_to_one(recommender):
    for because in recommender.recommend([0, 1, 4])["because"]:
        assert sum(because.values()) == pytest.approx(1)


def test_hidden_and_known_movies_do_not_overlap():
    likes = sp.csr_matrix(np.ones((3, 9), dtype=np.float32))
    known, hidden = hide(likes)
    assert known.getnnz(axis=1).tolist() == [5, 5, 5]
    assert (known + hidden != likes).nnz == 0


def test_perfect_scores_give_perfect_precision():
    likes = sp.csr_matrix(np.ones((2, 15), dtype=np.float32))
    known, hidden = hide(likes)
    assert evaluate(hidden.toarray(), known, hidden)["precision"] == 1


def test_short_films_are_dropped_and_titles_cleaned():
    films = pd.DataFrame(
        {
            "film_slug": ["court", "long"],
            "title": ["Court (2020)", "Long (2021)"],
            "year": [2020, 2021],
            "runtime_minutes": [12, 100],
            "directors": [None, [{"name": "A"}, {"name": "B"}, {"name": "C"}]],
            "genres": [None, ["Drama"]],
            "countries": [None, None],
            "imdb_id": ["tt1", "tt2"],
            "tmdb_id": [1, 2],
        }
    )
    picked = pick_films(films).iloc[0]
    assert (picked["title"], picked["director"]) == ("Long", "A, B")

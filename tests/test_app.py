import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from src.api import app
from src.model import Recommender

MOVIES = Recommender.load().movies


def index(title: str) -> int:
    return int(MOVIES.index[MOVIES["original_title"] == title][0])


def open_page(name: str, films: str = "") -> AppTest:
    script = f"""
import runpy
import streamlit as st
st.navigation = lambda *_, **__: type("Page", (), {{"run": lambda self: None}})()
runpy.run_path("app.py")["{name}"]()
"""
    page = AppTest.from_string(script, default_timeout=60)
    if films:
        page.query_params["films"] = films
    return page.run()


@pytest.mark.parametrize(
    "name",
    ["advice_page", "couple_page", "similar_page", "catalogue_page", "reliability_page"],
)
def test_page_renders(name):
    page = open_page(name)
    assert not page.exception
    assert page.title


def test_liking_then_hiding_a_movie():
    page = open_page("advice_page")
    page.button[0].click().run()
    assert not page.exception
    assert page.session_state["liked"] == [0]
    seen = next(button for button in page.button if button.label == "Déjà vu")
    seen.click().run()
    assert not page.exception
    assert seen.key not in {button.key for button in page.button}


def test_address_restores_the_liked_movies():
    movie = index("Interstellar")
    page = open_page("advice_page", f"{MOVIES['tmdb_id'][movie]}-0-abc")
    assert not page.exception
    assert page.session_state["liked"] == [movie]


def test_a_film_for_two():
    page = open_page("couple_page", str(MOVIES["tmdb_id"][index("Interstellar")]))
    page.multiselect(key="partner").set_value([index("Parasite")]).run()
    assert not page.exception
    assert page.header[0].value == "À voir ensemble"


def test_api_recommends_known_movies():
    client = TestClient(app)
    movie = int(MOVIES["tmdb_id"].iloc[index("Interstellar")])
    answer = client.post("/recommend", json={"liked": [movie], "count": 5})
    assert answer.status_code == 200
    assert len(answer.json()) == 5
    assert movie not in {advice["tmdb_id"] for advice in answer.json()}


def test_api_searches_french_and_original_titles():
    client = TestClient(app)
    for title in ("Spirited Away", "Voyage de Chihiro"):
        assert client.get("/movies", params={"title": title}).json()


def test_api_refuses_unknown_movies():
    assert TestClient(app).post("/recommend", json={"liked": [-1]}).status_code == 404

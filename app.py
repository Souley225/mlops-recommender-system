"""Interface Streamlit : streamlit run app.py"""

import base64
import html
import json
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.model import RESULTS, Recommender

INK, MUTED, RULE = "#F5EDE0", "#B5A797", "#43372F"
AMBER, DIM = "#F2B33D", "#6B5B4F"
POSTERS = "https://image.tmdb.org/t/p/w342"
GRID = 10
POPULAR = 1000  # films écartés par « moins connus »
GENRES = {
    "Action": "Action",
    "Adventure": "Aventure",
    "Animation": "Animation",
    "Comedy": "Comédie",
    "Crime": "Policier",
    "Documentary": "Documentaire",
    "Drama": "Drame",
    "Family": "Famille",
    "Fantasy": "Fantastique",
    "History": "Histoire",
    "Horror": "Horreur",
    "Music": "Musique",
    "Mystery": "Mystère",
    "Romance": "Romance",
    "Science Fiction": "Science-fiction",
    "Thriller": "Thriller",
    "War": "Guerre",
    "Western": "Western",
}
COUNTRIES = {
    "France": "France",
    "USA": "États-Unis",
    "UK": "Royaume-Uni",
    "Japan": "Japon",
    "South Korea": "Corée du Sud",
    "Italy": "Italie",
    "Spain": "Espagne",
    "Germany": "Allemagne",
    "Belgium": "Belgique",
    "Canada": "Canada",
    "India": "Inde",
    "Hong Kong": "Hong Kong",
    "China": "Chine",
    "Brazil": "Brésil",
    "Sweden": "Suède",
    "Denmark": "Danemark",
    "Australia": "Australie",
    "Mexico": "Mexique",
}
LENGTHS = {"Peu importe": 10_000, "1 h 30": 90, "2 h": 120, "2 h 30": 150}
# Réglages gardés d'une page à l'autre.
KEPT = ("start", "count", "liked", "partner", "genres", "length", "years", "country", "rare")

AUTHOR = "Souleymane Sall"
CODE = "https://github.com/Souley225/mlops-recommender-system"
LINKEDIN = "https://www.linkedin.com/in/souleymanes-sall"

STYLE = f"""<style>
.block-container {{max-width:1120px; padding-top:5rem}}
h1 {{font-size:clamp(2.8rem,7vw,5rem)!important; font-weight:900!important;
  line-height:.92!important; text-transform:uppercase}}
h2 {{font-size:2rem!important; font-weight:700!important; padding-top:2.2rem!important}}
.film b {{display:block; line-height:1.2}}
.film a {{color:{INK}; text-decoration:none}}
.film a:hover {{color:{AMBER}}}
.film span {{color:{MUTED}; font-size:.86rem; line-height:1.3; display:block; margin-top:.2rem}}
.st-key-cards {{display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:1.8rem 1rem;
  align-items:stretch}}
.st-key-cards img {{aspect-ratio:2/3; object-fit:cover}}
.st-key-cards > * {{width:100%!important; min-width:0}}
.st-key-cards > * > [data-testid=stVerticalBlock] {{height:100%}}
.st-key-cards [data-testid=stElementContainer]:has(.film) {{flex-grow:1}}
[data-testid=stBaseButton-primary] {{color:#15110F}}
@media (max-width:768px) {{.st-key-cards {{grid-template-columns:repeat(3,minmax(0,1fr))}}}}
@media (max-width:540px) {{.st-key-cards {{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
[data-testid=stElementToolbar] {{display:none}}
.noposter {{aspect-ratio:2/3; background:#251E1A; display:grid; place-items:center;
  padding:.6rem; text-align:center; color:{MUTED}}}
.st-key-first {{background:linear-gradient(100deg,#2B221D 30%,#15110F); padding:1.3rem;
  border-left:6px solid {AMBER}}}
.lead h3 {{font:900 clamp(2.2rem,5vw,3.6rem)/.95 'Big Shoulders Display',sans-serif; margin:0;
  color:{AMBER}; padding:0}}
.lead p {{margin:.5rem 0; font-size:1.08rem}}
.share {{display:grid; grid-template-columns:minmax(6rem,2fr) 3fr; gap:.3rem .9rem;
  align-items:center; margin-top:.4rem}}
.share i {{display:block; height:.7rem; background:{AMBER}}}
.facts {{display:flex; flex-wrap:wrap; gap:1rem 3rem; border-top:1px solid {RULE};
  padding-top:1rem}}
.facts b {{display:block; font:900 2.5rem/1 'Big Shoulders Display',sans-serif; color:{AMBER}}}
.facts span {{color:{MUTED}; display:block; max-width:15rem}}
.steps {{display:grid; grid-template-columns:12rem 1fr; margin:0; max-width:52rem}}
.steps dt, .steps dd {{margin:0; padding:.8rem 0; border-top:1px solid {RULE}}}
.steps dt {{font-weight:700}}
@media (max-width:760px) {{.steps {{grid-template-columns:1fr}}
  .steps dt {{padding-bottom:0}} .steps dd {{border:0; padding-top:.2rem}}}}
.st-key-profile {{position:fixed; top:.6rem; right:1.2rem; width:auto; z-index:999991}}
.st-key-profile button {{width:2.5rem; height:2.5rem; min-height:0; padding:0; border-radius:50%;
  background:{AMBER}!important; color:#15110F!important; border:0}}
.st-key-profile button p {{font-weight:700; font-size:.9rem}}
.st-key-profile button > div > div + div {{display:none}}
[role=radiogroup] {{gap:.4rem!important}}
[role=radiogroup] label {{border:1px solid {RULE}; border-radius:2rem;
  padding:.45rem 1rem; margin:0}}
[role=radiogroup] label > div:first-child {{display:none}}
[role=radiogroup] label > div:last-child {{margin:0; padding:0}}
[data-baseweb=tag], [data-baseweb=tag] span {{color:#15110F!important}}
[role=radiogroup] label:has(input:checked) {{background:{AMBER}; border-color:{AMBER}}}
[role=radiogroup] label:has(input:checked) p {{color:#15110F; font-weight:700}}
[role=radiogroup] label:has(input:focus-visible) {{outline:2px solid {INK}; outline-offset:2px}}
[data-testid=stAlertContainer] {{background:#251E1A; color:{INK}}}
.st-key-tabs {{display:none}}
.profile a {{display:flex; align-items:center; gap:.7rem; padding:.55rem 0; color:{INK};
  text-decoration:none}}
.profile a:hover {{color:{AMBER}}}
.profile a i {{width:1.25rem; height:1.25rem; background:currentColor}}
.profile span {{display:block; color:{MUTED}; font-size:.86rem; margin-bottom:.5rem}}
/* Téléphone et petite tablette : onglets en bas, à portée de pouce. */
@media (max-width:768px) {{
  [data-testid=stHeader] {{display:none}}
  .block-container {{padding:1rem 1rem 7rem}}
  .st-key-profile {{position:absolute; top:.7rem; right:1rem}}
  h1 {{font-size:2.2rem!important; padding:.5rem 3.4rem .6rem 0!important}}
  [role=radiogroup] label {{padding:.45rem .8rem}}
  .st-key-choices [data-testid=stHorizontalBlock] {{flex-wrap:nowrap}}
  .st-key-choices [data-testid=stColumn] {{min-width:0}}
  .share {{grid-template-columns:1fr; gap:.25rem}}
  h2 {{font-size:1.6rem!important; padding-top:1.2rem!important}}
  .facts {{gap:.8rem 1.8rem}}
  .facts b {{font-size:1.9rem}}
  [data-testid=stSidebar] {{display:none}}
  .stButton button, .stDownloadButton button, .stLinkButton a, .stPopover button,
  [role=radiogroup] label, [role=tab], .profile a {{min-height:2.75rem}}
  .st-key-profile .stPopover button {{width:2.75rem; height:2.75rem}}
  .st-key-first {{padding:.9rem}}
  .st-key-first [data-testid=stHorizontalBlock] {{flex-wrap:nowrap; gap:1rem}}
  .st-key-first [data-testid=stColumn] {{min-width:0}}
  .st-key-first [data-testid=stColumn]:first-child {{flex:0 0 34%}}
  .st-key-first [data-testid=stColumn] [data-testid=stHorizontalBlock] {{flex-wrap:wrap; gap:.5rem}}
  .lead h3 {{font-size:1.8rem}}
  .lead p {{font-size:.95rem}}
  .st-key-tabs {{display:flex; flex-flow:row nowrap; gap:0; position:fixed; left:0; right:0;
    bottom:0; width:100%; z-index:999990; background:#1C1613; border-top:1px solid {RULE};
    box-shadow:0 4px #1C1613;
    padding:.25rem .25rem calc(.25rem + env(safe-area-inset-bottom))}}
  .st-key-tabs > * {{flex:1 1 0; min-width:0; width:auto!important}}
  .st-key-tabs a {{flex-direction:column; justify-content:center; gap:.1rem; min-height:3.2rem;
    padding:.2rem 0; background:none!important; width:100%}}
  .st-key-tabs a p {{font-size:.75rem; color:{MUTED}}}
  .st-key-tabs a span {{color:{MUTED}}}
}}
</style>"""


# Données et mise en forme -----------------------------------------------------------------


@st.cache_resource
def load_recommender() -> Recommender:
    return Recommender.load()


@st.cache_data
def load_results() -> dict[str, Any]:
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def percent(value: float) -> str:
    return f"{100 * value:.0f}\u00a0%"


def number(value: float) -> str:
    return f"{value:,.0f}".replace(",", "\u202f")


def duration(minutes: float) -> str:
    return f"{int(minutes) // 60}\u00a0h\u00a0{int(minutes) % 60:02d}"


def french(names: list[str], words: dict[str, str]) -> str:
    return ", ".join(words.get(name, name) for name in names)


@st.cache_resource
def load_labels() -> list[str]:
    movies = load_recommender().movies
    return [
        f"{title} ({year:.0f})" + (f" · {original}" if original != title else "")
        for title, year, original in zip(
            movies["title"], movies["year"], movies["original_title"], strict=True
        )
    ]


def without_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))


@st.cache_resource
def load_search_labels() -> list[str]:
    """La recherche de Streamlit distingue « e » et « é ». On ajoute donc le titre sans accents,
    poussé hors de la partie visible du champ par des espaces larges."""
    plain = [without_accents(label) for label in load_labels()]
    return [
        label if label == simple else label + "\u2003" * 70 + simple
        for label, simple in zip(load_labels(), plain, strict=True)
    ]


def page_link(row: Any) -> str:
    link = f"https://www.themoviedb.org/movie/{row.tmdb_id}?language=fr"
    return f'<a href="{link}" target="_blank" rel="noopener">{html.escape(row.title)}</a>'


def facts(*items: tuple[str, str]) -> None:
    cells = "".join(f"<div><b>{value}</b><span>{text}</span></div>" for value, text in items)
    st.html(f'<div class="facts">{cells}</div>')


def show(fig: go.Figure, height: int, **layout: Any) -> None:
    fig.update_layout(
        height=height,
        margin={"l": 0, "r": 10, "t": 10, "b": 0},
        font={"family": "Figtree, sans-serif", "size": 14, "color": INK},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        separators=",\u202f",
        dragmode=False,
        showlegend=False,
    )
    fig.update_xaxes(gridcolor="#2E2622", zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#2E2622", zeroline=False, automargin=True)
    fig.update_layout(**layout)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def bars(values: pd.Series, texts: list[str], colors: str | list[str], height: int) -> None:
    fig = go.Figure(
        go.Bar(
            x=values,
            y=values.index,
            orientation="h",
            text=texts,
            textposition="outside",
            cliponaxis=False,
            marker={"color": colors},
            width=0.62,
            hovertemplate="%{y} : %{text}<extra></extra>",
        )
    )
    fig.update_xaxes(visible=False, range=[0, values.max() * 1.25])
    fig.update_yaxes(type="category", autorange="reversed", showgrid=False)
    show(fig, height)


# Choix de la personne ---------------------------------------------------------------------


def back_to_top() -> None:
    st.session_state["top"] = st.session_state.get("top", 0) + 1


def start_from(movie: int) -> None:
    st.session_state["start"] = movie
    back_to_top()


def like(movie: int) -> None:
    if movie not in st.session_state["liked"]:
        st.session_state["liked"] = [*st.session_state["liked"], movie]
    st.session_state["page"] = 0
    back_to_top()


def hide(movie: int) -> None:
    st.session_state["hidden"] = st.session_state["hidden"] | {movie}


def next_page() -> None:
    st.session_state["page"] += 1
    if not st.session_state["liked"]:
        back_to_top()


def restore_from_address() -> None:
    """Les films choisis sont dans l'adresse de la page : on peut la garder ou l'envoyer."""
    if "liked" in st.session_state:
        return
    ids = load_recommender().movies["tmdb_id"]

    def read(name: str) -> list[int]:
        asked = {int(x) for x in st.query_params.get(name, "").split("-")[:50] if x.isdecimal()}
        return ids.index[ids.isin(asked)].tolist()

    st.session_state["liked"] = read("films")
    st.session_state["start"] = next(iter(read("film")), None)


def main_reasons(because: dict[int, float]) -> str:
    """Les un ou deux films aimés qui comptent le plus dans ce conseil."""
    titles = load_recommender().movies["title"]
    ranked = sorted(because, key=because.__getitem__, reverse=True)
    main = [movie for movie in ranked[:2] if because[movie] >= 0.25] or ranked[:1]
    return " et ".join(titles[movie] for movie in main)


def filters() -> np.ndarray:
    """Films permis par les réglages choisis."""
    movies = load_recommender().movies
    allowed = np.ones(len(movies), dtype=bool)
    allowed[list(st.session_state["hidden"])] = False
    with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
        length = st.radio("Temps devant vous", list(LENGTHS), horizontal=True, key="length")
        with st.popover("Plus de réglages", icon=":material/tune:"):
            genres = st.pills(
                "Genres",
                list(GENRES),
                selection_mode="multi",
                format_func=GENRES.__getitem__,
                key="genres",
            )
            first, last = int(movies["year"].min()), int(movies["year"].max())
            st.session_state.setdefault("years", (first, last))
            st.slider("Année de sortie", first, last, key="years")
            start, end = st.session_state["years"]
            country = st.selectbox(
                "Pays",
                list(COUNTRIES),
                index=None,
                format_func=COUNTRIES.__getitem__,
                placeholder="Tous",
                key="country",
            )
            rare = st.toggle(
                "Films moins connus",
                help=f"Retire les {number(POPULAR)} films les plus aimés.",
                key="rare",
            )
    allowed &= (movies["runtime_minutes"] <= LENGTHS[length]).to_numpy()
    if genres:
        allowed &= movies["genres"].map(lambda names: bool(set(genres) & set(names))).to_numpy()
    allowed &= movies["year"].between(start, end).to_numpy()
    if country:
        allowed &= movies["countries"].map(lambda names: country in names).to_numpy()
    if rare:
        allowed[:POPULAR] = False
    return allowed


# Affiches ---------------------------------------------------------------------------------


def poster(row: Any) -> None:
    if pd.notna(row.poster):
        st.image(POSTERS + row.poster, width="stretch")
    else:
        st.html(f'<div class="noposter">{html.escape(row.title)}</div>')


def grid(movies: pd.DataFrame, action: str | None = None) -> None:
    """Affiches. « action » est le bouton placé dessous : "start", "like" ou aucun."""
    with st.container(key="cards"):
        for row in movies.itertuples():
            with st.container(gap="small"):
                poster(row)
                if "because_second" in movies:
                    text = (
                        f"Vous : {html.escape(main_reasons(row.because))}<br>"
                        f"L'autre : {html.escape(main_reasons(row.because_second))}"
                    )
                elif "because" in movies:
                    text = html.escape(f"Parce que vous aimez {main_reasons(row.because)}")
                else:
                    text = html.escape(row.director)
                st.html(
                    f'<div class="film"><b>{page_link(row)}</b>'
                    f"<span>{row.year:.0f} · {duration(row.runtime_minutes)}</span>"
                    f"<span>{text}</span></div>"
                )
                movie = int(row.Index)
                if action == "start":
                    st.button(
                        "Partir de ce film",
                        key=f"start-{movie}",
                        on_click=start_from,
                        args=(movie,),
                        width="stretch",
                    )
                elif action == "like":
                    st.button(
                        "J'aime",
                        key=f"like-{movie}",
                        icon=":material/favorite:",
                        on_click=like,
                        args=(movie,),
                        width="stretch",
                    )
                    if "because" in movies:
                        st.button(
                            "Déjà vu",
                            key=f"hide-{movie}",
                            type="tertiary",
                            on_click=hide,
                            args=(movie,),
                            width="stretch",
                        )


def lead(row: Any) -> None:
    """Le premier conseil, en grand, avec la part de chaque film aimé."""
    titles = load_recommender().movies["title"]
    ranked = sorted(row.because.items(), key=lambda item: -item[1])[:5]
    shares = "".join(
        f'<span>{html.escape(titles[movie])}</span><i style="width:{100 * share:.0f}%"></i>'
        for movie, share in ranked
    )
    if len(ranked) > 1:
        shares = f'<b>Ce qui le fait remonter</b><div class="share">{shares}</div>'
    else:
        shares = f"Parce que vous aimez {html.escape(main_reasons(row.because))}"
    with st.container(key="first"):
        left, right = st.columns([1, 3], gap="large")
        with left:
            poster(row)
        with right:
            st.html(
                f'<div class="lead"><h3>{html.escape(row.title)}</h3>'
                f"<p>{duration(row.runtime_minutes)} · {row.year:.0f} · "
                f"{html.escape(french(row.countries[:2], COUNTRIES))} · "
                f"{html.escape(french(row.genres[:3], GENRES))}<br>"
                f"De {html.escape(row.director)}</p>"
                f"{shares}</div>"
            )
            with st.container(horizontal=True):
                movie = int(row.Index)
                st.button(
                    "J'aime",
                    key=f"like-{movie}",
                    icon=":material/favorite:",
                    on_click=like,
                    args=(movie,),
                )
                st.button("Déjà vu", key=f"hide-{movie}", on_click=hide, args=(movie,))
                st.link_button(
                    "Voir la fiche", f"https://www.themoviedb.org/movie/{row.tmdb_id}?language=fr"
                )


# Pages ------------------------------------------------------------------------------------


def home_page() -> None:
    recommender = load_recommender()
    movies = recommender.movies
    st.title("Quel film ce soir\u202f?")
    left, right = st.columns([4, 1], vertical_alignment="bottom")
    movie = left.selectbox(
        "Un film que vous aimez",
        list(movies.index),
        index=None,
        key="start",
        format_func=load_search_labels().__getitem__,
        placeholder="Tapez un titre de film",
    )
    count = right.radio("Films conseillés", [5, GRID], horizontal=True, key="count")
    if movie is None:
        st.page_link(DISCOVER, label="Pas d'idée\u202f? Voir des affiches")
        return
    near = recommender.recommend([movie], count=count)
    if near.empty:
        st.info("Aucun film proche trouvé. Essayez un autre titre.")
        return
    st.header(f"Ceux qui aiment {movies['title'][movie]} aiment aussi")
    grid(near.drop(columns="because"), "start")
    if st.button("Affiner avec d'autres films", type="primary", on_click=like, args=(movie,)):
        st.switch_page(DISCOVER)
    with st.expander("Pourquoi ces films\u202f?"):
        links_chart(near)


def links_chart(near: pd.DataFrame) -> None:
    st.write(
        "Plus un film est haut, plus son lien avec le vôtre est fort. "
        "Le lien le plus fort n'est pas toujours celui du film le plus connu."
    )
    fig = go.Figure(
        go.Scatter(
            x=near["likes"],
            y=100 * near["score"] / near["score"].max(),
            mode="markers",
            marker={"size": 15, "color": AMBER},
            customdata=[html.escape(title) for title in near["title"]],
            hovertemplate="%{customdata}<br>%{x:,.0f} personnes l'aiment<extra></extra>",
        )
    )
    for title, likes, score in zip(near["title"], near["likes"], near["score"], strict=True):
        if score >= near["score"].nlargest(5).min():
            fig.add_annotation(
                x=np.log10(likes),
                y=100 * score / near["score"].max(),
                text=html.escape(title),
                showarrow=False,
                yshift=17,
            )
    fig.update_xaxes(title="Personnes qui l'aiment (échelle logarithmique)", type="log")
    fig.update_yaxes(title="Force du lien (100 = le plus fort)", range=[0, 115])
    show(fig, 380)


def discover_page() -> None:
    recommender = load_recommender()
    movies = recommender.movies
    st.title("Découvrir")
    st.write("Cliquez sur les films que vous aimez\u202f: chaque choix affine les conseils.")
    if st.session_state["liked"]:
        st.multiselect(
            "Vos films", list(movies.index), key="liked", format_func=load_labels().__getitem__
        )
    liked = st.session_state["liked"]
    allowed = filters()
    page = st.session_state["page"]
    if not liked:
        choice = movies[allowed]
        if choice.empty:
            st.info("Aucun film ne correspond. Élargissez les réglages.")
            return
        first = page * GRID % len(choice)
        grid(choice.iloc[first : first + GRID], "like")
        st.button("Voir d'autres films", on_click=next_page)
        return
    wanted = GRID * (page + 1) + 1
    advice = recommender.recommend(liked, allowed, wanted)
    if advice.empty:
        st.info("Aucun film ne correspond. Élargissez les réglages ou ajoutez un film aimé.")
        return
    lead(next(advice.head(1).itertuples()))
    if len(advice) > 1:
        st.header("Et aussi")
        grid(advice.iloc[1:], "like")
    with st.container(horizontal=True):
        if len(advice) == wanted:
            st.button("Voir plus de films", on_click=next_page)
        table = advice[["title", "original_title", "year", "director", "runtime_minutes"]]
        st.download_button(
            "Garder cette liste (CSV)",
            table.to_csv(index=False).encode("utf-8-sig"),
            "films_a_voir.csv",
            "text/csv",
        )


def couple_page() -> None:
    recommender = load_recommender()
    movies = list(recommender.movies.index)
    st.title("Un film pour deux")
    st.write(
        "Chacun donne ses films. Un conseil n'arrive en tête que s'il convient aux deux : "
        "c'est le moins convaincu qui décide du classement."
    )
    left, right = st.columns(2, gap="large")
    placeholder = "Tapez un titre"
    with left:
        first = st.multiselect(
            "Vous aimez",
            movies,
            key="liked",
            format_func=load_labels().__getitem__,
            placeholder=placeholder,
        )
    with right:
        second = st.multiselect(
            "L'autre personne aime",
            movies,
            key="partner",
            format_func=load_labels().__getitem__,
            placeholder=placeholder,
        )
    if not first or not second:
        st.info("Ajoutez au moins un film de chaque côté.")
        return
    allowed = filters()
    advice = recommender.recommend_for_two(first, second, allowed, GRID)
    if advice.empty:
        st.info("Aucun film ne relie vos deux listes. Ajoutez d'autres films ou élargissez.")
        return
    st.header("À voir ensemble")
    grid(advice)


def catalogue_page() -> None:
    st.title("Le catalogue")
    browse, figures = st.tabs(["Parcourir", "En chiffres"])
    with browse:
        browse_movies()
    with figures:
        catalogue_figures()


def browse_movies() -> None:
    movies = load_recommender().movies
    who = st.text_input("Titre ou cinéaste", max_chars=80, on_change=first_results)
    with st.container(key="choices"):
        a, b = st.columns(2)
    genre = a.selectbox(
        "Genre",
        list(GENRES),
        index=None,
        format_func=GENRES.__getitem__,
        placeholder="Tous",
        on_change=first_results,
    )
    country = b.selectbox(
        "Pays",
        list(COUNTRIES),
        index=None,
        format_func=COUNTRIES.__getitem__,
        placeholder="Tous",
        on_change=first_results,
    )
    found = movies
    if genre:
        found = found[found["genres"].map(lambda names: genre in names)]
    if country:
        found = found[found["countries"].map(lambda names: country in names)]
    if who:
        text = found["title"] + "|" + found["original_title"] + "|" + found["director"]
        found = found[
            text.map(without_accents).str.contains(without_accents(who), case=False, regex=False)
        ]
    st.write(f"{number(len(found))} film{'s' if len(found) > 1 else ''}, les plus aimés d'abord")
    shown = st.session_state.setdefault("shown", GRID)
    grid(found.head(shown))
    if len(found) > shown:
        st.button("Voir plus de films", on_click=more_results)


def first_results() -> None:
    st.session_state["shown"] = GRID


def more_results() -> None:
    st.session_state["shown"] += GRID


def catalogue_figures() -> None:
    movies = load_recommender().movies
    top = movies["likes"].head(POPULAR).sum() / movies["likes"].sum()
    st.header(f"{number(POPULAR)} films font {percent(top)} des coups de cœur")
    facts(
        (number(len(movies)), "films dans le catalogue"),
        (number(movies["likes"].sum()), "notes de 4 étoiles ou plus"),
        (f"{movies['year'].min():.0f} à {movies['year'].max():.0f}", "années de sortie"),
    )
    decade = (movies["year"] // 10 * 10).astype(int).clip(lower=1930)
    names = {year: "avant 1940" if year == 1930 else str(year) for year in sorted(decade.unique())}
    order = list(names.values())

    left, right = st.columns(2, gap="large")
    with left:
        st.header("Films par décennie")
        count = decade.map(names).value_counts().reindex(order)
        bars(count, [number(value) for value in count], AMBER, 360)
    with right:
        st.header("Pays de production")
        made = movies["countries"].explode().value_counts().head(10).rename(COUNTRIES)
        bars(made, [number(value) for value in made], AMBER, 360)

    shares = pd.DataFrame(
        {
            french_name: movies["genres"]
            .map(lambda genres, genre=name: genre in genres)
            .groupby(decade.map(names))
            .mean()
            for name, french_name in GENRES.items()
        }
    ).loc[order]
    trend = (shares.iloc[-1] - shares.iloc[0]).sort_values(ascending=False)
    shares = 100 * shares[trend.index].T
    st.header(f"Plus de films « {trend.index[0]} », moins de « {trend.index[-1]} »")
    st.write("Part des films de chaque décennie, en %. Un film peut avoir plusieurs genres.")
    fig = go.Figure(
        go.Heatmap(
            z=shares,
            x=order,
            y=shares.index,
            texttemplate="%{z:.0f}",
            colorscale=[[0, "#1E1815"], [1, "#8F5F10"]],
            textfont={"color": INK},
            zmax=45,
            zmin=0,
            showscale=False,
            xgap=2,
            ygap=2,
            hovertemplate="%{y}, %{x} : %{z:.0f} %<extra></extra>",
        )
    )
    fig.update_yaxes(type="category", autorange="reversed", showgrid=False)
    fig.update_xaxes(type="category", showgrid=False, side="top")
    show(fig, 560)
    st.caption("De haut en bas : du genre qui a le plus progressé à celui qui a le plus reculé.")


def project_page() -> None:
    results = load_results()
    model, popular = results["model"], results["popular"]
    st.title("Le projet")
    st.write(
        "Un système de recommandation, de la préparation des données à la mise en ligne. "
        f"Projet de data science et de machine learning réalisé par {AUTHOR}."
    )
    with st.container(horizontal=True):
        st.link_button("Code sur GitHub", CODE)
        st.link_button("LinkedIn", LINKEDIN)
    facts(
        (number(results["likes"]), "notes de 4 étoiles ou plus"),
        (number(results["people"]), "personnes"),
        (number(results["movies"]), "films"),
    )

    right_ones = f"{10 * model['precision']:.1f}".replace(".", ",")
    st.header(f"{right_ones} conseils sur 10 tombent juste")
    st.write(
        f"Le test porte sur {number(results['test_people'])} personnes absentes de "
        f"l'entraînement. Le modèle reçoit {results['known_movies']} films qu'elles aiment, et on "
        "compte combien des 10 films conseillés font partie des autres films qu'elles aiment "
        "(précision à 10). La référence propose à tout le monde les films les plus aimés."
    )
    names = ["Ce modèle", "Les films les plus aimés"]
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Conseils justes")
        values = pd.Series([model["precision"], popular["precision"]], index=names)
        bars(values, [percent(value) for value in values], [AMBER, DIM], 130)
    with right:
        st.subheader("Films différents conseillés")
        values = pd.Series([model["movies_shown"], popular["movies_shown"]], index=names)
        bars(values, [number(value) for value in values], [AMBER, DIM], 130)
    st.write(
        "Un bon conseil que la personne n'a pas encore vu compte ici comme une erreur. "
        "Les notes viennent d'un public passionné de cinéma, dont les goûts ne sont pas ceux "
        "de tout le monde."
    )

    st.header("Le modèle")
    st.markdown(
        "C'est du filtrage collaboratif : le modèle ne regarde ni le genre ni le résumé, "
        "seulement les films aimés par les mêmes personnes. L'algorithme est "
        "[EASE](https://arxiv.org/abs/1905.03375), une régression linéaire régularisée qui se "
        "calcule en une seule fois, sans réseau de neurones ni carte graphique. "
        "Il s'entraîne en cachant une grande partie des films de chacun, car un visiteur n'en "
        "donne que quelques-uns. Le score d'un film est une somme de liens, ce qui permet "
        "d'expliquer chaque conseil."
    )

    st.header("De l'entraînement à la mise en ligne")
    steps = {
        "Données": "Les versions des jeux Kaggle sont fixées dans le code. "
        "Une commande télécharge et prépare tout.",
        "Entraînement": "Une commande entraîne le modèle, le teste et enregistre les résultats "
        "affichés sur cette page.",
        "Contrôles": "À chaque modification, GitHub Actions vérifie le style, les types et "
        "lance les tests.",
        "Mise en ligne": "Si tout passe, l'application est envoyée sur Hugging Face, "
        "où elle tourne dans Docker.",
        "API": "Le modèle répond aussi à d'autres programmes par une API FastAPI, "
        "à lancer depuis le dépôt.",
    }
    rows = "".join(f"<dt>{name}</dt><dd>{text}</dd>" for name, text in steps.items())
    st.html(f'<dl class="steps">{rows}</dl>')
    st.caption(
        "Python, pandas, PyArrow, NumPy, SciPy, Streamlit, Plotly, FastAPI, pytest, ruff, mypy, "
        "Docker, GitHub Actions"
    )

    st.header("Les sources")
    st.markdown(
        "Notes : [Letterboxd Ratings](https://www.kaggle.com/datasets/titouann/"
        "letterboxd-140m-movies-ratings-2026), 2026, CC BY-NC 4.0, usage non commercial. "
        "Titres français : Wikidata. Affiches : TMDB. Ce site n'est ni approuvé ni certifié "
        "par TMDB ou Letterboxd."
    )


def profile_menu() -> None:
    """Rond en haut à droite de chaque page. Il ouvre les liens de l'auteur."""
    links = ""
    for name, link, icon in (
        ("LinkedIn", LINKEDIN, "linkedin"),
        ("Code sur GitHub", CODE, "github"),
    ):
        image = base64.b64encode(Path(f"assets/{icon}.svg").read_bytes()).decode()
        links += (
            f'<a href="{link}" target="_blank" rel="noopener"><i style="mask:'
            f'url(data:image/svg+xml;base64,{image}) center/contain no-repeat"></i>{name}</a>'
        )
    initials = "".join(word[0] for word in AUTHOR.split())
    with st.container(key="profile"), st.popover(initials):
        st.html(f'<div class="profile"><b>{AUTHOR}</b><span>Auteur du projet</span>{links}</div>')


DISCOVER = st.Page(discover_page, title="Découvrir", url_path="decouvrir")
# Page, puis nom court et icône pour les onglets du téléphone.
PAGES = {
    st.Page(home_page, title="Ce soir", default=True): ("Ce soir", "home"),
    DISCOVER: ("Découvrir", "explore"),
    st.Page(couple_page, title="Pour deux", url_path="deux"): ("Pour deux", "group"),
    st.Page(catalogue_page, title="Le catalogue", url_path="catalogue"): ("Catalogue", "movie"),
    st.Page(project_page, title="Le projet", url_path="projet"): ("Projet", "info"),
}


def phone_tabs(current: Any) -> None:
    with st.container(key="tabs"):
        for page, (name, icon) in PAGES.items():
            st.page_link(page, label=name, icon=f":material/{icon}:")
    for place, page in enumerate(PAGES, start=1):
        if page is current:
            active = f".st-key-tabs > :nth-child({place}) a"
            st.html(f"<style>{active} p, {active} span {{color:{AMBER}}}</style>")


def scroll_to_top() -> None:
    """Après un choix, les nouveaux conseils sont en haut de la page."""
    if times := st.session_state.get("top"):
        st.html(
            f"<script>/* {times} */document.querySelector('[data-testid=stMain]')"
            ".scrollTo({top: 0})</script>",
            unsafe_allow_javascript=True,
        )


def prepare() -> None:
    restore_from_address()
    st.session_state.setdefault("hidden", frozenset())
    st.session_state.setdefault("page", 0)
    # Réaffecter garde les choix d'une page à l'autre.
    for key in KEPT:
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


def remember() -> None:
    ids = load_recommender().movies["tmdb_id"]
    start = st.session_state["start"]
    chosen = {
        "film": "" if start is None else str(ids[start]),
        "films": "-".join(str(ids[movie]) for movie in st.session_state["liked"]),
    }
    for name, value in chosen.items():
        if value:
            st.query_params[name] = value
        elif name in st.query_params:
            del st.query_params[name]


def main() -> None:
    st.set_page_config(page_title="Quel film ce soir ?", page_icon="🎬", layout="wide")
    st.html(STYLE)
    prepare()
    page = st.navigation(list(PAGES), position="top")
    remember()
    profile_menu()
    page.run()
    phone_tabs(page)
    scroll_to_top()


main()

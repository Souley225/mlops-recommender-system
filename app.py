"""Interface Streamlit : streamlit run app.py"""

import html
import json
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.model import RESULTS, Recommender

INK, MUTED, RULE = "#F5EDE0", "#B5A797", "#43372F"
AMBER, DIM = "#F2B33D", "#6B5B4F"
POSTERS = "https://image.tmdb.org/t/p/w342"
CARD_WIDTH = 158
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
KEPT = ("liked", "partner", "genres", "length", "years", "country", "rare")

STYLE = f"""<style>
.block-container {{max-width:1120px; padding-top:5rem}}
h1 {{font-size:clamp(2.8rem,7vw,5rem)!important; font-weight:900!important;
  line-height:.92!important; text-transform:uppercase}}
h2 {{font-size:2rem!important; font-weight:700!important; padding-top:2.2rem!important}}
.film b {{display:block; line-height:1.2}}
.film a {{color:{INK}; text-decoration:none}}
.film a:hover {{color:{AMBER}}}
.film span {{color:{MUTED}; font-size:.86rem; line-height:1.3; display:block; margin-top:.2rem}}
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


def like(movie: int) -> None:
    st.session_state["liked"] = [*st.session_state["liked"], movie]


def hide(movie: int) -> None:
    st.session_state["hidden"] = st.session_state["hidden"] | {movie}


def next_page() -> None:
    st.session_state["page"] += 1


def restore_from_address() -> None:
    """Les films aimés sont dans l'adresse de la page : on peut la garder ou l'envoyer."""
    if "liked" in st.session_state:
        return
    ids = load_recommender().movies["tmdb_id"]
    asked = {int(x) for x in st.query_params.get("films", "").split("-")[:50] if x.isdecimal()}
    st.session_state["liked"] = ids.index[ids.isin(asked)].tolist()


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


def buttons(movie: int, seen: bool) -> None:
    st.button("J'aime", key=f"like-{movie}", on_click=like, args=(movie,), width="stretch")
    if seen:
        st.button("Déjà vu", key=f"hide-{movie}", on_click=hide, args=(movie,), width="stretch")


def grid(movies: pd.DataFrame, clickable: bool = True) -> None:
    with st.container(horizontal=True, gap="small"):
        for row in movies.itertuples():
            with st.container(width=CARD_WIDTH, gap="small"):
                poster(row)
                if "because_second" in movies:
                    text = (
                        f"Vous : {main_reasons(row.because)}<br>"
                        f"L'autre : {main_reasons(row.because_second)}"
                    )
                    text = "<br>".join(html.escape(part) for part in text.split("<br>"))
                elif "because" in movies:
                    text = html.escape(f"Parce que vous aimez {main_reasons(row.because)}")
                else:
                    text = html.escape(row.director)
                st.html(
                    f'<div class="film"><b>{page_link(row)}</b>'
                    f"<span>{row.year:.0f} · {duration(row.runtime_minutes)}</span>"
                    f"<span>{text}</span></div>"
                )
                if clickable:
                    buttons(int(row.Index), "because" in movies)


def lead(row: Any) -> None:
    """Le premier conseil, en grand, avec la part de chaque film aimé."""
    titles = load_recommender().movies["title"]
    ranked = sorted(row.because.items(), key=lambda item: -item[1])[:5]
    shares = "".join(
        f'<span>{html.escape(titles[movie])}</span><i style="width:{100 * share:.0f}%"></i>'
        for movie, share in ranked
    )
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
                f'<b>Ce qui le fait remonter</b><div class="share">{shares}</div></div>'
            )
            with st.container(horizontal=True):
                movie = int(row.Index)
                st.button("J'aime", key=f"like-{movie}", on_click=like, args=(movie,))
                st.button("Déjà vu", key=f"hide-{movie}", on_click=hide, args=(movie,))
                st.link_button(
                    "Voir la fiche", f"https://www.themoviedb.org/movie/{row.tmdb_id}?language=fr"
                )


# Pages ------------------------------------------------------------------------------------


def advice_page() -> None:
    recommender = load_recommender()
    movies = recommender.movies
    st.title("Quel film ce soir\u202f?")
    liked = st.multiselect(
        "Des films que vous aimez",
        list(movies.index),
        key="liked",
        format_func=load_labels().__getitem__,
        placeholder="Tapez un titre, en français ou en version originale",
    )
    if not liked:
        st.header("Ou cliquez sur ceux que vous aimez")
        start = st.session_state["page"] * GRID % len(movies)
        grid(movies.iloc[start : start + GRID])
        st.button("Voir d'autres films", on_click=next_page)
        return
    allowed = filters()
    advice = recommender.recommend(liked, allowed, GRID + 1)
    if advice.empty:
        st.info("Aucun film ne correspond. Élargissez les réglages ou ajoutez un film aimé.")
        return
    lead(next(advice.head(1).itertuples()))
    if len(liked) < 3:
        st.caption("Ajoutez deux ou trois films pour des conseils plus précis.")
    if len(advice) > 1:
        st.header("Et aussi")
        grid(advice.iloc[1:])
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
    grid(advice, clickable=False)


def similar_page() -> None:
    recommender = load_recommender()
    movies = recommender.movies
    st.title("Autour d'un film")
    movie = st.selectbox(
        "Film de départ", list(movies.index), key="center", format_func=load_labels().__getitem__
    )
    row = movies.loc[movie]
    rank = int(movie) + 1
    facts(
        (number(row["likes"]), "personnes l'ont noté 4 étoiles ou plus"),
        (f"n° {number(rank)}", f"sur {number(len(movies))} films, du plus au moins aimé"),
        (duration(row["runtime_minutes"]), f"{row['year']:.0f}, de {html.escape(row['director'])}"),
    )
    near = recommender.recommend([movie], count=GRID)
    if near.empty:
        st.info("Aucun film proche trouvé.")
        return
    st.header("Ceux qui l'aiment aiment aussi")
    grid(near.drop(columns="because"), clickable=False)

    st.header("Le lien le plus fort n'est pas le film le plus connu")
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


def catalogue_page() -> None:
    movies = load_recommender().movies
    top = movies["likes"].head(POPULAR).sum() / movies["likes"].sum()
    st.title(f"{number(POPULAR)} films font {percent(top)} des coups de cœur")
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
            colorscale=[[0, "#1E1815"], [1, AMBER]],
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

    st.header("Parcourir")
    a, b, c = st.columns(3)
    genre = a.selectbox(
        "Genre", list(GENRES), index=None, format_func=GENRES.__getitem__, placeholder="Tous"
    )
    country = b.selectbox(
        "Pays", list(COUNTRIES), index=None, format_func=COUNTRIES.__getitem__, placeholder="Tous"
    )
    who = c.text_input("Titre ou cinéaste", max_chars=80)
    found = movies
    if genre:
        found = found[found["genres"].map(lambda names: genre in names)]
    if country:
        found = found[found["countries"].map(lambda names: country in names)]
    if who:
        text = found["title"] + "|" + found["original_title"] + "|" + found["director"]
        found = found[text.str.contains(who, case=False, regex=False)]
    st.write(f"{number(len(found))} film{'s' if len(found) > 1 else ''}")
    st.dataframe(
        pd.DataFrame(
            {
                "Affiche": ("https://image.tmdb.org/t/p/w92" + found["poster"]),
                "Titre": found["title"],
                "Année": found["year"].astype(int),
                "De": found["director"],
                "Durée": found["runtime_minutes"],
                "Genres": found["genres"].map(lambda names: french(names, GENRES)),
                "Aimé par": found["likes"],
            }
        ).head(300),
        hide_index=True,
        width="stretch",
        height=460,
        row_height=70,
        column_config={
            "Affiche": st.column_config.ImageColumn(width="small"),
            "Année": st.column_config.NumberColumn(format="%d"),
            "Durée": st.column_config.NumberColumn(format="%d min"),
            "Aimé par": st.column_config.ProgressColumn(
                format="%d", min_value=0, max_value=int(movies["likes"].max())
            ),
        },
    )
    if len(found) > 300:
        st.caption("Les 300 plus aimés sont affichés.")


def reliability_page() -> None:
    results = load_results()
    model, popular = results["model"], results["popular"]
    st.title(f"{10 * model['precision']:.1f} conseils sur 10 tombent juste".replace(".", ","))
    st.write(
        f"Le modèle a appris sur {number(results['people'])} personnes. Pour le tester, on prend "
        f"{number(results['test_people'])} personnes qu'il n'a jamais vues. On lui donne "
        f"{results['known_movies']} films qu'elles aiment, et on compte combien des 10 films "
        "conseillés font partie des autres films qu'elles aiment."
    )
    names = ["Ce modèle", "Les films les plus aimés"]
    left, right = st.columns(2, gap="large")
    with left:
        st.header("Conseils justes")
        values = pd.Series([model["precision"], popular["precision"]], index=names)
        bars(values, [percent(value) for value in values], [AMBER, DIM], 130)
    with right:
        st.header("Films différents conseillés")
        values = pd.Series([model["movies_shown"], popular["movies_shown"]], index=names)
        bars(values, [number(value) for value in values], [AMBER, DIM], 130)
    st.write(
        f"Proposer les mêmes {popular['movies_shown']} films à tout le monde marche déjà bien. "
        "Le modèle fait mieux, et il fait découvrir beaucoup plus de films. Un bon conseil que la "
        "personne n'a pas encore vu compte ici comme une erreur."
    )
    st.header("D'où viennent les données")
    st.markdown(
        "Notes : [Letterboxd Ratings](https://www.kaggle.com/datasets/titouann/"
        "letterboxd-140m-movies-ratings-2026), 2026, CC BY-NC 4.0, usage non commercial. "
        "Titres français : Wikidata. Affiches : TMDB. Ce site n'est ni approuvé ni certifié "
        "par TMDB ou Letterboxd."
    )


PAGES = [
    st.Page(advice_page, title="Ce soir", default=True),
    st.Page(couple_page, title="Pour deux", url_path="deux"),
    st.Page(similar_page, title="Autour d'un film", url_path="film"),
    st.Page(catalogue_page, title="Le catalogue", url_path="catalogue"),
    st.Page(reliability_page, title="Fiabilité", url_path="fiabilite"),
]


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
    liked = "-".join(str(ids[movie]) for movie in st.session_state["liked"])
    if liked:
        st.query_params["films"] = liked
    elif "films" in st.query_params:
        del st.query_params["films"]


def main() -> None:
    st.set_page_config(page_title="Quel film ce soir ?", page_icon="🎬", layout="wide")
    st.html(STYLE)
    prepare()
    page = st.navigation(PAGES, position="top")
    remember()
    page.run()


main()

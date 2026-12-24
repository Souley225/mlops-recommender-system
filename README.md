# Quel film ce soir ?

Tapez un film que vous aimez, l'application en propose 5 ou 10 autres. Pour des conseils plus précis, cliquez sur d'autres films qui vous plaisent. Elle connaît 10 161 films, de 1911 à 2026.

**[Tester la démo](https://huggingface.co/spaces/sallsou/mlops-recommender-system)** (le premier chargement peut prendre une minute si le Space est en veille)

| Page | Contenu |
| --- | --- |
| Ce soir | un film que vous aimez, puis 5 ou 10 conseils |
| Découvrir | des affiches à aimer d'un clic, et des conseils qui s'affinent ; réglages de durée, de genre, de pays et d'époque |
| Pour deux | films qui conviennent à deux personnes |
| Le catalogue | recherche par titre, cinéaste, genre et pays, et le catalogue en chiffres |
| Le projet | résultats du test, modèle, chaîne de mise en ligne et sources |

Vos films sont gardés dans l'adresse de la page : on peut la mettre en favori ou l'envoyer.

## Résultats

Test sur 10 000 personnes que le modèle n'a jamais vues. Il reçoit 5 films qu'elles aiment et en conseille 10. Un conseil est juste si le film fait partie des autres films qu'elles aiment.

| | Conseils justes | Au moins un conseil juste | Films différents conseillés |
| --- | --- | --- | --- |
| Les films les plus aimés, les mêmes pour tous | 39,5 % | 90,5 % | 13 |
| Ce modèle | 46,8 % | 96,7 % | 3 940 |

Un bon conseil que la personne n'a pas encore vu ou noté compte ici comme une erreur.

## Méthode

1. **Garder ce que les gens aiment.** Un film est « aimé » à partir de 4 étoiles sur 5. On garde les films d'au moins une heure aimés par 500 personnes ou plus, et les personnes qui en aiment au moins 10.
2. **Compter les goûts communs.** Pour chaque paire de films, combien de personnes aiment les deux.
3. **Apprendre les liens entre films.** Le modèle est une régression linéaire à solution directe ([EASE](https://arxiv.org/abs/1905.03375), Steck 2019). Il s'entraîne comme si 90 % des films de chacun étaient cachés, car un visiteur n'en donne que quelques-uns.
4. **Conseiller et expliquer.** Le score d'un film est la somme de ses liens avec les films donnés. L'explication affichée est la part de chacun dans cette somme.
5. **Pour deux.** Les scores de chaque personne sont ramenés à la même échelle, et le plus faible des deux décide du classement.

### Limites

- Les notes viennent de Letterboxd, dont le public est passionné de cinéma. Ses goûts ne sont pas ceux de tout le monde.
- Les films récents y sont très présents : les plus aimés du catalogue sont sortis en 2025.
- Un film aimé par moins de 500 personnes n'est pas dans le catalogue.

## Données

| Source | Utilisation | Version | Licence |
| --- | --- | --- | --- |
| [Letterboxd Ratings](https://www.kaggle.com/datasets/titouann/letterboxd-140m-movies-ratings-2026) (Kaggle) | notes et fiches des films | 2 | CC BY-NC 4.0 |
| [TMDB Movies](https://www.kaggle.com/datasets/alanvourch/tmdb-movies-daily-updates) (Kaggle) | adresses des affiches | 1099 | voir la page |
| [Wikidata](https://www.wikidata.org) | titres français | jour du téléchargement | CC0 |

Les versions sont fixées dans `src/data.py`, qui télécharge tout. Les notes brutes ne sont pas dans ce dépôt : il contient seulement les liens entre films et les fiches. La licence des notes interdit un usage commercial, le modèle publié est donc réservé au même usage.

Ce projet utilise des images de TMDB, sans être approuvé ni certifié par TMDB ou Letterboxd.

## Lancer le projet

Python 3.11. Le modèle entraîné est dans le dépôt :

```bash
pip install -r requirements.txt
streamlit run app.py          # interface
uvicorn src.api:app           # API, documentation sur http://localhost:8000/docs
```

Pour tout refaire :

```bash
pip install -r requirements-dev.txt
python -m src.data            # télécharge et prépare les données
python -m src.train           # entraîne et teste, environ 6 minutes
pytest
```

Les deux jeux Kaggle sont publics. Si `src.data` demande une connexion, créez une clé sur [kaggle.com/settings](https://www.kaggle.com/settings).

```bash
curl "localhost:8000/movies?title=chihiro"      # trouver l'identifiant d'un film
curl -X POST localhost:8000/recommend -H "Content-Type: application/json" \
  -d '{"liked": [129, 157336], "count": 5}'
```

| Fichier | Rôle |
| --- | --- |
| `app.py` | interface Streamlit |
| `src/data.py` | téléchargement et préparation des données |
| `src/model.py` | modèle, conseils et explications |
| `src/train.py` | entraînement et test |
| `src/api.py` | API FastAPI |

Projet réalisé par [Souleymane Sall](https://www.linkedin.com/in/souleymanes-sall). Le code est sous licence [MIT](LICENSE).

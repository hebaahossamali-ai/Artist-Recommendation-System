
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

print("Loading IMDb data...")

# 1. Load datasets
names = pd.read_csv(
    "name_basics_small.csv",
    usecols=["nconst", "primaryName", "primaryProfession"],
    dtype="string"
)

credits = pd.read_csv(
    "actor_credits.csv",
    dtype="string"
)

titles = pd.read_csv(
    "title_basics_small.csv",
    usecols=["tconst", "primaryTitle", "genres"],
    dtype="string"
)

# 2. Keep only people registered as actors or actresses
names = names.dropna(subset=["nconst", "primaryName"])

names["primaryProfession"] = names["primaryProfession"].fillna("")

names = names[
    names["primaryProfession"].apply(
        lambda value: bool(
            {"actor", "actress"} & set(value.split(","))
        )
    )
]

# 3. Keep only valid actor credits
credits = credits.dropna(subset=["nconst", "tconst"])

credits = credits[
    credits["nconst"].isin(names["nconst"])
]

# 4. Connect actors with their works and genres
print("Preparing actor profiles...")

credits = credits.merge(
    titles,
    on="tconst",
    how="inner"
)

credits["genres"] = credits["genres"].fillna("")

# 5. Prepare genre features
def prepare_genres(value):

    if pd.isna(value) or value == "\\N":
        return ""

    genres = [
        genre.strip()
        for genre in value.split(",")
        if genre.strip() and genre.strip() != "\\N"
    ]

    return " ".join(
        ["genre_" + genre for genre in genres] * 2
    )


credits["genre_features"] = credits["genres"].apply(
    prepare_genres
)

# 6. Create actor features
credits["feature_text"] = (
    "work_" + credits["tconst"] + " " +
    credits["genre_features"]
)

# 7. Build one profile for each actor
profiles = credits.groupby("nconst").agg(
    feature_text=("feature_text", " ".join),
    title_ids=("tconst", lambda x: set(x))
).reset_index()

# 8. Add actor names
profiles = profiles.merge(
    names[["nconst", "primaryName"]].drop_duplicates(
        subset=["nconst"]
    ),
    on="nconst",
    how="inner"
)

profiles = profiles.dropna(
    subset=["primaryName"]
).reset_index(drop=True)

print("Number of actor profiles:", len(profiles))

# 9. Prepare work information
title_lookup = (
    titles.drop_duplicates(subset=["tconst"])
    .set_index("tconst")[["primaryTitle", "genres"]]
    .to_dict("index")
)

# 10. Build TF-IDF model
print("Building TF-IDF model...")

actor_matrix = None

if not profiles.empty:

    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\b\w+\b",
        lowercase=False,
        min_df=2,
        max_features=100000,
        sublinear_tf=True
    )

    try:
        actor_matrix = vectorizer.fit_transform(
            profiles["feature_text"]
        )
    except ValueError:
        actor_matrix = None

print("Actor recommendation model is ready!")


# 11. Search for actors
def search_actors(query, limit=20):

    if not query or not query.strip():
        return []

    results = profiles[
        profiles["primaryName"].str.lower().str.contains(
            query.strip().lower(),
            regex=False,
            na=False
        )
    ]

    return (
        results["primaryName"]
        .drop_duplicates()
        .head(limit)
        .tolist()
    )


# 12. Recommend similar actors
def recommend_actors(actor_name, number=5):

    if not actor_name or not actor_name.strip():
        return pd.DataFrame()

    if actor_matrix is None:
        return pd.DataFrame()

    matches = profiles[
        profiles["primaryName"].str.lower()
        == actor_name.strip().lower()
    ]

    if matches.empty:
        return pd.DataFrame()

    actor_index = matches.index[0]

    similarities = (
        actor_matrix[actor_index] @ actor_matrix.T
    ).toarray().flatten()

    similarities[actor_index] = -1

    candidate_indices = np.argsort(similarities)[::-1][:number]

    recommendations = []

    selected_titles = set(
        profiles.iloc[actor_index]["title_ids"]
    )

    for index in candidate_indices:

        candidate = profiles.iloc[index]

        candidate_titles = set(candidate["title_ids"])

        shared_titles = selected_titles.intersection(
            candidate_titles
        )

        shared_work_names = []
        shared_work_genres = set()

        for title_id in sorted(shared_titles):

            work = title_lookup.get(title_id)

            if work is None:
                continue

            work_name = work["primaryTitle"]

            if pd.notna(work_name):
                shared_work_names.append(str(work_name))

            work_genres = work["genres"]

            if pd.notna(work_genres):
                for genre in str(work_genres).split(","):

                    genre = genre.strip()

                    if genre and genre != "\\N":
                        shared_work_genres.add(genre)

        recommendations.append({
            "Actor": candidate["primaryName"],
            "Similarity": round(
                float(similarities[index]) * 100, 2
            ),
            "Shared Works Count": len(shared_titles),
            "Shared Work Titles": ", ".join(shared_work_names),
            "Common Genres": ", ".join(
                sorted(shared_work_genres)
            )
        })

    return pd.DataFrame(recommendations)


# 13. Test the recommendation system
if __name__ == "__main__":

    print("\nSearching for Leonardo DiCaprio...")
    print(search_actors("Leonardo DiCaprio"))

    print("\nSimilar actors:")

    result = recommend_actors(
        "Leonardo DiCaprio",
        number=5
    )

    print(result.to_string(index=False))

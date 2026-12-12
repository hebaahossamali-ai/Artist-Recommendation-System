import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# Load Data
# ==========================================

names = pd.read_csv(
    "name_basics_small.csv",
    usecols=["nconst", "primaryName", "primaryProfession"],
    dtype="string"
)

titles = pd.read_csv(
    "title_basics_small.csv",
    usecols=["tconst", "primaryTitle", "genres"],
    dtype="string"
)

credits = pd.read_csv(
    "director_credits.csv",
    dtype="string"
)


# ==========================================
# Clean Data
# ==========================================

names = names.dropna(
    subset=["nconst", "primaryName"]
)

titles = titles.dropna(
    subset=["tconst"]
)

credits = credits.dropna(
    subset=["tconst", "nconst"]
)

# Keep only people whose IMDb professions include director
names = names[
    names["primaryProfession"]
    .fillna("")
    .str.split(",")
    .apply(lambda professions: "director" in professions)
]


# ==========================================
# Prepare Genres
# ==========================================

def prepare_genres(genres):

    if pd.isna(genres) or genres == "\\N":
        return []

    return [
        genre.strip()
        for genre in genres.split(",")
        if genre.strip()
    ]


# ==========================================
# Merge Data
# ==========================================

director_data = credits.merge(
    names,
    on="nconst",
    how="inner"
)

director_data = director_data.merge(
    titles,
    on="tconst",
    how="inner"
)

director_data = director_data.drop_duplicates(
    subset=["nconst", "tconst"]
)

director_data["genre_list"] = director_data["genres"].apply(
    prepare_genres
)


# ==========================================
# Build Director Profiles
# ==========================================

director_profiles = {}

for director_id, group in director_data.groupby("nconst"):

    director_name = group["primaryName"].iloc[0]

    all_genres = []

    for genres in group["genre_list"]:
        all_genres.extend(genres)

    genre_text = " ".join(all_genres)

    if not genre_text.strip():
        continue

    director_profiles[director_id] = {
        "Director": director_name,
        "Genres": set(all_genres),
        "Genre Text": genre_text,
        "Movie IDs": set(group["tconst"].dropna()),
        "Movie Titles": set(group["primaryTitle"].dropna())
    }


# ==========================================
# TF-IDF Similarity
# ==========================================

director_ids = list(director_profiles.keys())

director_matrix = None

if director_ids:

    director_texts = [
        director_profiles[director_id]["Genre Text"]
        for director_id in director_ids
    ]

    try:
        vectorizer = TfidfVectorizer()

        director_matrix = vectorizer.fit_transform(
            director_texts
        )

    except ValueError:
        director_matrix = None


# ==========================================
# Search Directors
# ==========================================

def search_directors(query, limit=20):

    if not query or not query.strip():
        return pd.DataFrame(
            columns=["nconst", "primaryName"]
        )

    available_names = names[
        names["nconst"].isin(director_ids)
    ]

    results = available_names[
        available_names["primaryName"].str.contains(
            query.strip(),
            case=False,
            na=False,
            regex=False
        )
    ]

    return (
        results[["nconst", "primaryName"]]
        .drop_duplicates()
        .head(limit)
        .reset_index(drop=True)
    )


# ==========================================
# Recommend Similar Directors
# ==========================================

def recommend_directors(director_name, number=5):

    if not director_name or not director_name.strip():
        return pd.DataFrame()

    matching = names[
        (
            names["primaryName"].str.lower()
            == director_name.strip().lower()
        )
        & names["nconst"].isin(director_ids)
    ]

    if matching.empty or director_matrix is None:
        return pd.DataFrame()

    director_id = matching.iloc[0]["nconst"]

    selected_index = director_ids.index(director_id)

    selected_profile = director_profiles[director_id]

    similarities = cosine_similarity(
        director_matrix[selected_index],
        director_matrix
    ).flatten()

    recommendations = []

    for index, other_id in enumerate(director_ids):

        if other_id == director_id:
            continue

        other_profile = director_profiles[other_id]

        common_genres = (
            selected_profile["Genres"]
            & other_profile["Genres"]
        )

        recommendations.append({

            "Director": other_profile["Director"],

            "Similarity": round(
                float(similarities[index]), 4
            ),

            "Shared Works Count": len(
                selected_profile["Movie IDs"]
                & other_profile["Movie IDs"]
            ),

            "Shared Work Titles": ", ".join(
                sorted(
                    selected_profile["Movie Titles"]
                    & other_profile["Movie Titles"]
                )
            ),

            "Common Genres": ", ".join(
                sorted(common_genres)
            )
        })

    result = pd.DataFrame(recommendations)

    if result.empty:
        return result

    result = result.sort_values(
        by=["Similarity", "Shared Works Count"],
        ascending=False
    )

    return result.head(number).reset_index(drop=True)
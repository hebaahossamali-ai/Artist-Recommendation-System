
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

print("Loading music artists dataset...")

# 1. Load dataset
df = pd.read_csv(
    "artists.csv",
    usecols=[
        "artist_lastfm",
        "tags_lastfm",
        "ambiguous_artist",
        "listeners_lastfm"
    ],
    encoding="utf-8-sig",
    dtype="string",
    low_memory=False
)

# 2. Clean missing values
df = df.dropna(
    subset=["artist_lastfm", "tags_lastfm"]
)

df["artist_lastfm"] = df["artist_lastfm"].str.strip()
df["tags_lastfm"] = df["tags_lastfm"].str.lower().str.strip()

# 3. Remove ambiguous artists
df = df[
    df["ambiguous_artist"].str.lower() == "false"
]

# 4. Keep artists with vocal-related tags
singer_tags = {
    "singer",
    "singers",
    "vocalist",
    "vocalists",
    "female vocalists",
    "male vocalists",
    "female vocalist",
    "male vocalist",
    "singer-songwriter",
    "singer songwriter",
    "rapper",
    "rap vocalist",
    "frontman",
    "frontwoman",
    "lead vocalist",
    "pop vocalist"
}

def is_singer(tags):

    if pd.isna(tags):
        return False

    tag_list = {
        tag.strip()
        for tag in tags.split(";")
    }

    return bool(tag_list.intersection(singer_tags))


df = df[
    df["tags_lastfm"].apply(is_singer)
].copy()

# 5. Remove non-musical tags
unwanted_tags = {
    "seen live", "favorites", "favourites",
    "love", "awesome", "overrated",
    "want to see live", "beautiful",
    "genius", "amazing", "legend",
    "chill", "relax", "favorite", "favourite"
}

def clean_tags(tags):

    tag_list = tags.split(";")

    cleaned = [
        tag.strip()
        for tag in tag_list
        if tag.strip() not in unwanted_tags
    ]

    return "; ".join(cleaned)


df["tags_lastfm"] = df["tags_lastfm"].apply(clean_tags)

# 6. Remove empty values
df = df[
    (df["artist_lastfm"] != "") &
    (df["tags_lastfm"] != "")
]

# 7. Convert listeners to numbers
df["listeners_lastfm"] = pd.to_numeric(
    df["listeners_lastfm"],
    errors="coerce"
).fillna(0)

# 8. Remove duplicate artist names
df = df.drop_duplicates(
    subset=["artist_lastfm"],
    keep="first"
).reset_index(drop=True)

print("Singer dataset loaded successfully!")
print("Number of singers:", len(df))

# 9. Build TF-IDF model
artist_matrix = None
model = None

if len(df) >= 2:

    vectorizer = TfidfVectorizer(
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        min_df=2,
        max_features=50000
    )

    try:
        artist_matrix = vectorizer.fit_transform(
            df["tags_lastfm"]
        )

        model = NearestNeighbors(
            metric="cosine",
            algorithm="brute",
            n_neighbors=min(6, len(df)),
            n_jobs=-1
        )

        model.fit(artist_matrix)

        print("Singer recommendation model is ready!")

    except ValueError:
        artist_matrix = None
        model = None


# 10. Search singers
def search_artists(query, limit=10):

    if not query or not query.strip():
        return []

    results = df[
        df["artist_lastfm"].str.lower().str.contains(
            query.strip().lower(),
            regex=False,
            na=False
        )
    ]

    return (
        results["artist_lastfm"]
        .head(limit)
        .tolist()
    )


# 11. Recommend similar singers
def recommend_singers(artist_name, number=5):

    if (
        not artist_name
        or not artist_name.strip()
        or model is None
        or artist_matrix is None
    ):
        return pd.DataFrame()

    matches = df[
        df["artist_lastfm"].str.lower()
        == artist_name.strip().lower()
    ]

    if matches.empty:
        return pd.DataFrame()

    artist_index = matches.index[0]

    recommendation_count = min(
        number + 1,
        len(df)
    )

    distances, indices = model.kneighbors(
        artist_matrix[artist_index],
        n_neighbors=recommendation_count
    )

    recommendations = []

    for distance, index in zip(
        distances[0],
        indices[0]
    ):

        if index == artist_index:
            continue

        recommendations.append({
            "Artist": df.iloc[index]["artist_lastfm"],
            "Similarity": round(
                (1 - distance) * 100, 2
            )
        })

    return pd.DataFrame(recommendations).head(number)

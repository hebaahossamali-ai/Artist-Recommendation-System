
import streamlit as st
import pandas as pd
import requests
import importlib

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="MuseMatch",
    page_icon="🎬",
    layout="wide"
)

# ==========================================
# LOAD MODELS
# ==========================================

try:
    singer_module = importlib.import_module("singer_recommendation")
    actor_module = importlib.import_module("actor_recommendation")
    director_module = importlib.import_module("director_recommendation")

    search_artists = singer_module.search_artists
    recommend_singers = singer_module.recommend_singers

    search_actors = actor_module.search_actors
    recommend_actors = actor_module.recommend_actors

    search_directors = director_module.search_directors
    recommend_directors = director_module.recommend_directors

except Exception as e:
    st.error("Could not load recommendation models.")
    st.exception(e)
    st.stop()


# ==========================================
# IMAGE URLS
# ==========================================

IMAGES = {
    "Home": "https://images.unsplash.com/photo-1489599849927-2ee91cede3ba?w=1400",
    "Singers": "https://images.unsplash.com/photo-1506157786151-b8491531f063?w=1400",
    "Actors": "https://images.unsplash.com/photo-1500648767791-00dcc994a43e?w=1400",
    "Directors": "https://images.unsplash.com/photo-1485846234645-a62644f84728?w=1400",
    "About": "https://images.unsplash.com/photo-1440404653325-ab127d49abc1?w=1400"
}

CATEGORY_IMAGES = {
    "Singers": "https://images.unsplash.com/photo-1506157786151-b8491531f063?w=900",
    "Actors": "https://images.unsplash.com/photo-1500648767791-00dcc994a43e?w=900",
    "Directors": "https://images.unsplash.com/photo-1485846234645-a62644f84728?w=900"
}


# ==========================================
# CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

.stApp {
    background-color: #090909;
    color: white;
    font-family: 'Poppins', sans-serif;
}

[data-testid="stSidebar"] {
    background-color: #151515;
    border-right: 1px solid #333;
}

[data-testid="stSidebar"] * {
    color: white;
}

.hero {
    background: linear-gradient(135deg, #450000, #111111);
    border: 1px solid #651414;
    border-radius: 20px;
    padding: 35px 20px;
    text-align: center;
    margin-bottom: 25px;
}

.hero-label {
    color: #ff3030;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 4px;
}

.hero-title {
    color: white;
    font-size: 38px;
    font-weight: 800;
    margin: 12px 0;
}

.hero-description {
    color: #cccccc;
    font-size: 15px;
}

.section-title {
    color: #ff3030;
    font-size: 25px;
    font-weight: 700;
    margin: 25px 0 15px;
}

.artist-card {
    background: #181818;
    border: 1px solid #333;
    border-radius: 14px;
    padding: 12px;
    margin-bottom: 18px;
}

.artist-card h3 {
    color: #ff3030 !important;
}

.stButton > button {
    background: #d71920;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: bold;
    width: 100%;
}

.stButton > button:hover {
    background: #ff3030;
    color: white;
}

.stTextInput input {
    background: #202020;
    color: white;
}

div[data-baseweb="select"] > div {
    background: #202020;
    color: white;
}

.footer {
    text-align: center;
    color: #888;
    padding: 30px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# OPENVERSE ARTIST IMAGE SEARCH
# ==========================================

@st.cache_data(ttl=86400, show_spinner=False)
def get_artist_image(name):

    try:
        response = requests.get(
            "https://api.openverse.org/v1/images/",
            params={
                "q": str(name) + " portrait",
                "page_size": 5,
                "mature": "false"
            },
            headers={"User-Agent": "MuseMatch/1.0"},
            timeout=(2, 4)
        )

        if response.status_code == 200:

            results = response.json().get("results", [])

            for item in results:

                image_url = item.get("thumbnail") or item.get("url")

                if image_url and image_url.startswith("https://"):

                    return {
                        "url": image_url,
                        "creator": item.get("creator", "Unknown"),
                        "license": item.get("license", "See source"),
                        "source": item.get("foreign_landing_url", "")
                    }

    except requests.RequestException:
        pass

    except Exception:
        pass

    return None


# ==========================================
# HERO FUNCTION
# ==========================================

def show_hero(label, title, description, image):

    st.markdown(f"""
    <div class="hero">
        <div class="hero-label">{label}</div>
        <div class="hero-title">{title}</div>
        <div class="hero-description">{description}</div>
    </div>
    """, unsafe_allow_html=True)

    st.image(image, use_container_width=True)


# ==========================================
# SEARCH RESULT NORMALIZATION
# ==========================================

def get_names(results):

    if results is None:
        return []

    if isinstance(results, pd.DataFrame):

        if results.empty:
            return []

        # Prefer actual names over database IDs
        possible_columns = [
            "primaryName",
            "Artist",
            "Actor",
            "Director",
            "name"
        ]

        for column in possible_columns:

            if column in results.columns:

                return (
                    results[column]
                    .dropna()
                    .astype(str)
                    .tolist()
                )

        return (
            results.iloc[:, 0]
            .dropna()
            .astype(str)
            .tolist()
        )

    if isinstance(results, pd.Series):
        return results.dropna().astype(str).tolist()

    if isinstance(results, str):
        return [results]

    if isinstance(results, dict):
        return list(results.keys())

    try:
        return [
            str(item)
            for item in results
            if item is not None
        ]

    except TypeError:
        return []


def valid_value(value):

    if value is None:
        return False

    if isinstance(value, (list, dict)):
        return True

    try:
        return not pd.isna(value)

    except (TypeError, ValueError):
        return True


# ==========================================
# RECOMMENDATION DISPLAY
# ==========================================

def display_recommendations(data, category):

    if data is None:
        st.warning("No recommendations found.")
        return

    if isinstance(data, list):
        data = pd.DataFrame(data)

    if not isinstance(data, pd.DataFrame):
        st.error("Unexpected recommendation format.")
        return

    if data.empty:
        st.warning("No recommendations found.")
        return

    name_columns = {
        "Singers": "Artist",
        "Actors": "Actor",
        "Directors": "Director"
    }

    name_column = name_columns[category]

    if name_column not in data.columns:

        st.error(f"Missing column: {name_column}")

        st.write(
            "Available columns:",
            list(data.columns)
        )

        return

    st.markdown(
        '<div class="section-title">✨ Recommended For You</div>',
        unsafe_allow_html=True
    )

    columns = st.columns(3)

    for index, (_, artist) in enumerate(data.iterrows()):

        name = artist.get(name_column, "Unknown")

        if not valid_value(name):
            name = "Unknown"

        name = str(name)

        with columns[index % 3]:

            st.markdown(
                '<div class="artist-card">',
                unsafe_allow_html=True
            )

            artist_image = get_artist_image(name)

            if artist_image:

                st.image(
                    artist_image["url"],
                    use_container_width=True
                )

                creator = artist_image["creator"]
                license_name = artist_image["license"]

                st.caption(
                    f"Photo: {creator} | License: {license_name}"
                )

                if artist_image["source"]:

                    st.markdown(
                        f"[Image source]({artist_image['source']})"
                    )

            else:

                st.image(
                    CATEGORY_IMAGES[category],
                    use_container_width=True
                )

                st.caption("Illustrative category image")

            st.markdown(f"### {name}")

            similarity = artist.get("Similarity")

            if valid_value(similarity):

                st.write(
                    f"**Similarity:** {similarity}"
                )

            if category in ["Actors", "Directors"]:

                fields = [
                    ("Shared Works Count", "Shared Works"),
                    ("Common Genres", "Common Genres"),
                    ("Shared Work Titles", "Shared Titles")
                ]

                for field, label in fields:

                    value = artist.get(field)

                    if valid_value(value):

                        st.write(
                            f"**{label}:** {value}"
                        )

            st.markdown(
                "</div>",
                unsafe_allow_html=True
            )


# ==========================================
# NAVIGATION
# ==========================================

pages = [
    "Home",
    "Singers",
    "Actors",
    "Directors",
    "About"
]

requested_page = st.query_params.get("page", "Home")

if requested_page not in pages:
    requested_page = "Home"

page = st.sidebar.radio(
    "NAVIGATION",
    pages,
    index=pages.index(requested_page)
)

st.sidebar.markdown("---")

st.sidebar.markdown("""
<div style="text-align:center;">
    <h2 style="color:#ff3030;">🎬 MuseMatch</h2>
    <p>Artist Recommendation System</p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# HOME PAGE
# ==========================================

if page == "Home":

    show_hero(
        "WELCOME TO MUSEMATCH",
        "Discover Your Next Favorite Artist",
        "Explore artists, find similarities, and discover new favorites.",
        IMAGES["Home"]
    )

    st.markdown(
        '<div class="section-title">Explore Our Categories</div>',
        unsafe_allow_html=True
    )

    columns = st.columns(3)

    category_info = [
        ("Singers", "Discover singers and musical styles."),
        ("Actors", "Find actors with similar movies."),
        ("Directors", "Explore similar cinematic styles.")
    ]

    for col, (category, description) in zip(columns, category_info):

        with col:

            st.image(
                CATEGORY_IMAGES[category],
                use_container_width=True
            )

            st.markdown(f"### {category}")

            st.write(description)

            if st.button(
                f"Explore {category}",
                key=f"home_{category}"
            ):

                st.query_params["page"] = category
                st.rerun()

    st.markdown("""
    <div class="footer">
        © 2026 MuseMatch | Discover. Explore. Enjoy.
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# SINGERS PAGE
# ==========================================

elif page == "Singers":

    show_hero(
        "MUSIC DISCOVERY",
        "🎤 Discover Singers",
        "Find artists who match your musical taste.",
        IMAGES["Singers"]
    )

    query = st.text_input(
        "Search for a singer",
        placeholder="Enter singer name..."
    )

    if query.strip():

        try:

            search_results = search_artists(
                query,
                limit=20
            )

            singer_names = get_names(search_results)

            if singer_names:

                selected = st.selectbox(
                    "Choose a singer",
                    singer_names,
                    key="singer_select"
                )

                number = st.slider(
                    "Number of recommendations",
                    1,
                    10,
                    5,
                    key="singer_number"
                )

                if st.button("Find Similar Singers"):

                    with st.spinner("Finding similar singers..."):

                        result = recommend_singers(
                            selected,
                            number=number
                        )

                    display_recommendations(
                        result,
                        "Singers"
                    )

            else:

                st.info("No singers found.")

        except Exception as e:

            st.error("Singer search failed.")
            st.exception(e)


# ==========================================
# ACTORS PAGE
# ==========================================

elif page == "Actors":

    show_hero(
        "CINEMA DISCOVERY",
        "🎭 Discover Actors",
        "Find actors with similar movies and genres.",
        IMAGES["Actors"]
    )

    query = st.text_input(
        "Search for an actor",
        placeholder="Enter actor name..."
    )

    if query.strip():

        try:

            search_results = search_actors(
                query,
                limit=20
            )

            actor_names = get_names(search_results)

            if actor_names:

                selected = st.selectbox(
                    "Choose an actor",
                    actor_names,
                    key="actor_select"
                )

                number = st.slider(
                    "Number of recommendations",
                    1,
                    10,
                    5,
                    key="actor_number"
                )

                if st.button("Find Similar Actors"):

                    with st.spinner("Finding similar actors..."):

                        result = recommend_actors(
                            selected,
                            number=number
                        )

                    display_recommendations(
                        result,
                        "Actors"
                    )

            else:

                st.info("No actors found.")

        except Exception as e:

            st.error("Actor search failed.")
            st.exception(e)


# ==========================================
# DIRECTORS PAGE
# ==========================================

elif page == "Directors":

    show_hero(
        "FILMMAKER DISCOVERY",
        "🎬 Discover Directors",
        "Explore directors with similar cinematic styles.",
        IMAGES["Directors"]
    )

    query = st.text_input(
        "Search for a director",
        placeholder="Enter director name..."
    )

    if query.strip():

        try:

            search_results = search_directors(
                query,
                limit=20
            )

            director_names = get_names(search_results)

            if director_names:

                selected = st.selectbox(
                    "Choose a director",
                    director_names,
                    key="director_select"
                )

                number = st.slider(
                    "Number of recommendations",
                    1,
                    10,
                    5,
                    key="director_number"
                )

                if st.button("Find Similar Directors"):

                    with st.spinner("Finding similar directors..."):

                        result = recommend_directors(
                            selected,
                            number=number
                        )

                    display_recommendations(
                        result,
                        "Directors"
                    )

            else:

                st.info("No directors found.")

        except Exception as e:

            st.error("Director search failed.")
            st.exception(e)


# ==========================================
# ABOUT PAGE
# ==========================================

elif page == "About":

    show_hero(
        "ABOUT OUR PROJECT",
        "About MuseMatch",
        "Discover the connections between artists.",
        IMAGES["About"]
    )

    st.markdown("""
    ## What is MuseMatch?

    MuseMatch is an Artist Recommendation System
    that helps users discover new singers, actors,
    and directors.

    ## Our Goals

    - Discover similar artists.
    - Explore shared works and genres.
    - Find new entertainment recommendations.

    ## Our Categories

    - 🎤 Singers
    - 🎭 Actors
    - 🎬 Directors
    """)

    st.markdown("""
    <div class="footer">
        Made with ❤️ using Python and Streamlit
    </div>
    """, unsafe_allow_html=True)

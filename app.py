
"""Interface Streamlit pour Projet_TAI_SIFT."""

from pathlib import Path

import cv2
import streamlit as st

from sift_detector import load_image
from feature_matching import get_object_names
from multi_object_detection import (
    detect_all_objects,
    best_localization_for_class
)
from visualization import boxes_image, matches_image
from object_localization import draw_polygon


# ---------- Configuration ----------
st.set_page_config(
    page_title="Projet_TAI_SIFT",
    layout="wide"
)


# ---------- Style CSS ----------
st.markdown("""
<style>

/* Fond général */
.stApp {
    background-color: #15121F;
    color: #E9DDFB;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #15121F;
    border-right: 1px solid #392C4D;
}

/* Titres */
h1, h2, h3 {
    color: #E9DDFB !important;
    font-weight: 650;
}

h1 {
    letter-spacing: -0.5px;
}

.stCaption {
    color: #A99ABF !important;
}

/* Boutons */
.stButton > button {
    background-color: #B794F6;
    color: #191322;
    border: none;
    border-radius: 10px;
    padding: 0.55rem 1.2rem;
    font-weight: 650;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background-color: #D0B5FF;
    color: #15121F;
    border: none;
}

/* Selectbox */
.stSelectbox > div > div {
    background-color: #302442;
    border: 1px solid #59446F;
    border-radius: 8px;
    color: #E9DDFB;
}

/* Radio buttons */
.stRadio label {
    color: #E9DDFB !important;
}

/* Sliders */
.stSlider [data-baseweb="slider"] {
    accent-color: #B794F6;
}

/* Images */
[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid #493858;
}

/* Expanders */
[data-testid="stExpander"] {
    background-color: #211A30;
    border: 1px solid #493858;
    border-radius: 10px;
}

/* Messages */
.stAlert {
    border-radius: 10px;
}

/* Séparateurs */
hr {
    border-color: #493858;
}

/* Texte secondaire */
[data-testid="stMarkdownContainer"] p {
    color: #D5C8E5;
}

</style>
""", unsafe_allow_html=True)


# ---------- En-tête ----------
st.title("Reconnaissance et localisation d'objets")

st.divider()


SCENES_DIR = Path("Dataset/Scenes")
METRICS_FILE = Path("Résultats/Metrics/metrics.txt")


# ---------- Sidebar ----------
st.sidebar.header("Scène")

scene_files = sorted(SCENES_DIR.glob("*.png"))

if not scene_files:
    st.error(f"Aucune scène dans {SCENES_DIR}")
    st.stop()

scene_name = st.sidebar.selectbox(
    "Choisir une scène",
    [p.name for p in scene_files]
)

scene = load_image(SCENES_DIR / scene_name)

st.sidebar.divider()

st.sidebar.header("Mode")

mode = st.sidebar.radio(
    "Mode",
    ["Détection multi-objets", "Recherche par nom"],
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.header("Paramètres")

ratio = st.sidebar.slider(
    "Ratio Lowe", 0.60, 0.90, 0.80, 0.01
)

min_matches = st.sidebar.slider(
    "min_matches", 5, 20, 7, 1
)

min_inliers = st.sidebar.slider(
    "min_inliers", 4, 20, 6, 1
)


# ---------- Colonnes ----------
col1, col2 = st.columns(2, gap="large")

with col1:
    st.subheader("Scène sélectionnée")
    st.image(
        cv2.cvtColor(scene, cv2.COLOR_BGR2RGB),
        width="stretch"
    )


# ---------- Mode 1 : multi-objets ----------
if mode == "Détection multi-objets":

    if st.button("Lancer la détection"):

        with st.spinner("Détection en cours..."):

            dets = detect_all_objects(
                scene,
                ratio=ratio,
                min_matches=min_matches,
                min_inliers=min_inliers
            )

        with col2:
            st.subheader(
                f"Résultat — {len(dets)} objet(s) détecté(s)"
            )

            if dets:
                st.image(
                    cv2.cvtColor(
                        boxes_image(scene, dets),
                        cv2.COLOR_BGR2RGB
                    ),
                    width="stretch"
                )
            else:
                st.warning("Aucun objet détecté.")

        if dets:

            st.divider()
            st.subheader("Détails des détections")

            for d in dets:
                st.write(
                    f"- **{d['object_name']}** — "
                    f"{d['num_inliers']} inliers — "
                    f"score {d['score']}"
                )

            st.divider()

            st.subheader("Image 1 — Correspondances")

            st.image(
                cv2.cvtColor(
                    matches_image(scene, dets),
                    cv2.COLOR_BGR2RGB
                ),
                width="stretch"
            )

            st.subheader("Image 2 — Polygones + noms")

            st.image(
                cv2.cvtColor(
                    boxes_image(scene, dets),
                    cv2.COLOR_BGR2RGB
                ),
                width="stretch"
            )


# ---------- Mode 2 : recherche par nom ----------
else:

    obj = st.sidebar.selectbox(
        "Objet",
        get_object_names()
    )

    if st.button("Rechercher"):

        with st.spinner("Recherche..."):

            det = best_localization_for_class(
                obj,
                scene,
                ratio=ratio,
                min_matches=min_matches,
                min_inliers=min_inliers
            )

        with col2:

            st.subheader(f"Résultat — {obj}")

            if det is not None:

                out = draw_polygon(
                    scene,
                    det["polygon"],
                    label=obj
                )

                st.image(
                    cv2.cvtColor(out, cv2.COLOR_BGR2RGB),
                    width="stretch"
                )

                st.success(
                    f"Détecté : {det['num_inliers']} inliers"
                )

            else:
                st.warning("Objet non détecté.")


# ---------- Métriques ----------
st.divider()

with st.expander(
    "Métriques d'évaluation (Résultats/Metrics/metrics.txt)"
):

    if METRICS_FILE.exists():

        st.text(
            METRICS_FILE.read_text(encoding="utf-8")
        )

    else:

        st.info(
            "Lancer `python main.py evaluate` "
            "pour générer les métriques."
        )

"""Mood-Dynamic Playlist: Streamlit demo (2026 redesign).

Algorithm by Shaurya Gaur and Patrick J. Donnelly (Soundbendor Lab, Oregon State University):
a KNN in valence-arousal space gathers candidate songs near the next ideal step toward the
destination mood, then an audio-feature distance picks the candidate that sounds closest.

The original demo is kept at archive/stream_v1.py (git tag `streamlit-v1-archive`).
"""
from __future__ import annotations

import html
import json
import re
import random

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import algos
import prodplay
from songdataset import SongDataset

_ST = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:2])
STRETCH = {"width": "stretch"} if _ST >= (1, 46) else {"use_container_width": True}
embed = getattr(st, "iframe", None) or components.iframe

st.set_page_config(
    page_title="Mood-Dynamic Playlist · Soundbendor Lab",
    page_icon="static/favicon.png",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DATA_PATH = "static/deezer-std-all.csv"
with open("columns.json") as f:
    COLS = json.load(f)

ORANGE = "#D73F09"   # OSU Beaver Orange: start of the journey
CYAN = "#35C2D6"     # end of the journey
QUADRANTS = {        # (valence sign, arousal sign) -> label, colour
    "happy": ("Happy · Excited", "#F2B134"),
    "tense": ("Tense · Angry", "#E5533D"),
    "sad": ("Sad · Gloomy", "#6C8FD0"),
    "calm": ("Calm · Content", "#3FB59B"),
}
QUAD_TARGET = {"happy": (1.0, 1.2), "tense": (-1.0, 1.2), "sad": (-1.0, -1.2), "calm": (1.0, -1.2)}

FEATURE_SETS = {
    "Spotify audio features": "spotify",
    "Million Song Dataset (timbre, loudness)": "msd",
}
METRICS = {
    "Euclidean": (algos.euclidean_score, "Straight-line distance to the ideal next sound"),
    "Manhattan": (algos.manhattan_score, "Sum of per-feature differences"),
    "Cosine": (algos.cosine_score, "Direction of change, ignoring size"),
    "Jaccard": (algos.jaccard_score, "Weighted overlap of feature values"),
    "Random": (algos.neighbors_rand, "Baseline: any mood-matched neighbour"),
}
AUDIO_FEATURES = {
    "sp_energy": "Energy",
    "sp_danceability": "Danceability",
    "sp_acousticness": "Acousticness",
    "sp_valence": "Positivity",
    "sp_tempo": "Tempo",
    "sp_loudness": "Loudness",
    "sp_instrumentalness": "Instrumentalness",
}

CITATIONS = """
- S. Gaur and P. J. Donnelly. **Generating Smooth Mood-Dynamic Playlists with Audio Features and KNN.**
  *EvoMUSART 2024*, LNCS 14633, pp. 162–178. Springer, 2024.
  [doi:10.1007/978-3-031-56992-0_11](https://doi.org/10.1007/978-3-031-56992-0_11)
- S. Gaur. **Mood-Dynamic Playlist: Interpolating a Path of Emotions Using a KNN Algorithm.**
  Honors Baccalaureate thesis, Oregon State University, 2023.
  [ScholarsArchive](https://ir.library.oregonstate.edu/concern/honors_college_theses/mg74qt94q)
- P. J. Donnelly and S. Gaur. **Mood Dynamic Playlist: Interpolating a musical path between emotions
  using a KNN algorithm.** *IHIET-AI 2022*, AHFE Open Access vol. 23.
  [doi:10.54941/ahfe100894](https://doi.org/10.54941/ahfe100894)
"""

# --------------------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;700&display=swap');

.stApp {
  font-family: 'Inter', system-ui, sans-serif;
  background:
    radial-gradient(1100px 520px at 0% -8%, rgba(215,63,9,.20), transparent 62%),
    radial-gradient(900px 480px at 100% 4%, rgba(53,194,214,.13), transparent 60%),
    #0E0F13;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1180px; }
h1, h2, h3, .hero-title, .section-title { font-family: 'Space Grotesk', 'Inter', sans-serif; }

.hero { padding: .4rem 0 1.4rem; }
.eyebrow { font-size: .78rem; letter-spacing: .16em; text-transform: uppercase; color: #F08A5D; font-weight: 600; }
.hero-title {
  font-size: clamp(2.4rem, 6vw, 4.1rem); font-weight: 700; line-height: 1.02; margin: .35rem 0 .7rem;
  background: linear-gradient(92deg, #FF7A45 0%, #F2B134 45%, #35C2D6 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.hero-sub { font-size: 1.12rem; color: #B9BCC8; max-width: 44rem; line-height: 1.55; }
.hero-credit { margin-top: .9rem; font-size: .88rem; color: #8B8FA0; }
.hero-credit a { color: #D8DAE3; text-decoration: none; border-bottom: 1px solid rgba(255,255,255,.25); }

.section-title { font-size: 1.3rem; font-weight: 700; margin: 1.6rem 0 .2rem; color: #F2F2F6; }
.section-title .n { color: #F08A5D; margin-right: .45rem; }
.section-hint { color: #8B8FA0; font-size: .92rem; margin-bottom: .7rem; }

.song-card {
  border-radius: 16px; padding: 14px 16px; margin-top: .35rem;
  background: rgba(255,255,255,.035); border: 1px solid rgba(255,255,255,.08);
}
.song-card .role { font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; font-weight: 600; }
.song-card .t { font-size: 1.08rem; font-weight: 600; color: #F2F2F6; margin-top: .2rem; }
.song-card .a { color: #9EA2B3; font-size: .92rem; }
.chip {
  display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .76rem; font-weight: 600;
  margin-top: .5rem; border: 1px solid currentColor; background: rgba(255,255,255,.03);
}
.coord { color: #7D8193; font-size: .78rem; margin-left: .5rem; font-variant-numeric: tabular-nums; }

.track {
  display: flex; align-items: center; gap: 14px; padding: 10px 12px; border-radius: 14px;
  background: rgba(255,255,255,.03); border: 1px solid rgba(255,255,255,.06); margin-bottom: 8px;
}
.track:hover { background: rgba(255,255,255,.06); }
.track .num {
  flex: 0 0 34px; height: 34px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
  font-weight: 700; color: #0E0F13; font-family: 'Space Grotesk', sans-serif;
}
.track .meta { flex: 1; min-width: 0; }
.track .t { color: #F2F2F6; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.track .a { color: #9EA2B3; font-size: .88rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.track .chip { margin: 0 0 0 .5rem; font-size: .66rem; padding: 0 8px; white-space: nowrap; vertical-align: 1px; }
.track a.sp {
  flex: 0 0 32px; height: 32px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
  background: #1DB954; color: #0E0F13 !important; text-decoration: none; font-size: .8rem;
}


[data-testid="stMetric"] {
  background: rgba(255,255,255,.035); border: 1px solid rgba(255,255,255,.08);
  border-radius: 14px; padding: 12px 16px;
}
[data-testid="stMetricValue"] { font-family: 'Space Grotesk', sans-serif; }
.stButton button, .stDownloadButton button { border-radius: 999px; font-weight: 600; }
.footer { color: #6F7385; font-size: .82rem; margin-top: 3rem; padding-top: 1rem; border-top: 1px solid rgba(255,255,255,.07); }
.footer a { color: #9EA2B3; }
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_catalog() -> pd.DataFrame:
    cols = COLS["deezer"] + list(AUDIO_FEATURES)
    df = pd.read_csv(DATA_PATH, index_col=0, usecols=cols).dropna(subset=["valence", "arousal"])
    df["label"] = df["track_name"].astype(str) + " — " + df["artist_name"].astype(str)
    return df.sort_values(["artist_name", "track_name"], key=lambda s: s.str.lower())


@st.cache_resource(show_spinner="Building the mood map…")
def load_dataset(sets: tuple) -> SongDataset:
    cols = list(COLS["deezer"])
    for s in sets:
        cols += COLS[s]
    return SongDataset(
        name="Deezer", cols=cols, path=DATA_PATH, knn=True, verbose=False,
        feat_index=5, arousal=4, valence=3,
    )


def quadrant(v: float, a: float) -> str:
    if a >= 0:
        return "happy" if v >= 0 else "tense"
    return "calm" if v >= 0 else "sad"


def blend(c1: str, c2: str, t: float) -> str:
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(a, b))


def step_colors(n: int) -> list:
    return [blend(ORANGE, CYAN, i / max(n - 1, 1)) for i in range(n)]


catalog = load_catalog()
LABELS = catalog["label"].to_dict()
DEFAULT_ORIG, DEFAULT_DEST = 554866, 534268   # the original demo's defaults

# --------------------------------------------------------------------------------------
# Sidebar: algorithm settings
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Algorithm settings")
    chosen_sets = st.multiselect(
        "Audio features for choosing the next song",
        list(FEATURE_SETS), default=["Spotify audio features"],
        help="Stage 2 of the algorithm compares songs by these features so each transition sounds smooth.",
    )
    if not chosen_sets:
        st.warning("Pick at least one feature set; using Spotify features.")
        chosen_sets = ["Spotify audio features"]
    metric_name = st.radio(
        "Distance metric", list(METRICS), index=0,
        captions=[m[1] for m in METRICS.values()],
    )
    neighbors_k = st.slider(
        "Neighbours (K)", 3, 31, value=11, step=2,
        help="How many mood-matched candidates the KNN offers at each step.",
    )
    st.divider()
    st.markdown("**About**")
    st.caption(
        "Songs and moods come from the Deezer Mood Detection dataset, joined with "
        "Spotify audio features. Values are standardized (z-scores)."
    )

sets_key = tuple(FEATURE_SETS[s] for s in chosen_sets)
dataset = load_dataset(sets_key)
valid_ids = [i for i in catalog.index if i in dataset.full_df.index]
valid_set = set(valid_ids)


def pick_near(quad: str) -> int:
    v, a = QUAD_TARGET[quad]
    pool = catalog.loc[catalog.index.isin(valid_set)]
    d = (pool["valence"] - v) ** 2 + (pool["arousal"] - a) ** 2
    return int(random.choice(d.nsmallest(40).index.tolist()))


# Session state defaults
ss = st.session_state
if "orig" not in ss or ss.orig not in valid_set:
    ss.orig = DEFAULT_ORIG if DEFAULT_ORIG in valid_set else valid_ids[0]
if "dest" not in ss or ss.dest not in valid_set:
    ss.dest = DEFAULT_DEST if DEFAULT_DEST in valid_set else valid_ids[-1]
ss.setdefault("result", None)


def set_journey(a: str, b: str):
    ss.orig, ss.dest = pick_near(a), pick_near(b)


def surprise():
    ss.orig, ss.dest = random.sample(valid_ids, 2)


def swap():
    ss.orig, ss.dest = ss.dest, ss.orig


# --------------------------------------------------------------------------------------
# Hero
# --------------------------------------------------------------------------------------
st.markdown(
    f"""
<div class="hero">
  <div class="eyebrow">Soundbendor Lab · Oregon State University</div>
  <div class="hero-title">Mood-Dynamic Playlist</div>
  <div class="hero-sub">Pick the song that matches how you feel now and one for where you want to end up.
  The algorithm charts a smooth path between them through {len(catalog):,} songs, moving step by step
  in both emotion and sound.</div>
  <div class="hero-credit">By <a href="https://github.com/s7g4" target="_blank">Shaurya Gaur</a>
  and <a href="https://soundbendor.org/" target="_blank">Patrick J. Donnelly</a> ·
  EvoMUSART 2024 · Algorithm settings in the sidebar (›)</div>
</div>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------------------
# Step 1: journey
# --------------------------------------------------------------------------------------
st.markdown('<div class="section-title"><span class="n">01</span>Choose a journey</div>'
            '<div class="section-hint">Start from a preset, or search any song below.</div>',
            unsafe_allow_html=True)
presets = [
    ("Lift me up", "sad", "happy"),
    ("Cool off", "tense", "calm"),
    ("Fire up", "calm", "tense"),
    ("Let it out", "happy", "sad"),
]
pcols = st.columns(len(presets) + 1)
for col, (label, a, b) in zip(pcols, presets):
    col.button(f"{label}", on_click=set_journey, args=(a, b), **STRETCH,
               help=f"{QUADRANTS[a][0]} → {QUADRANTS[b][0]}")
pcols[-1].button("Surprise me", on_click=surprise, **STRETCH)


def song_card(role: str, sid: int, color: str) -> str:
    row = catalog.loc[sid]
    q = quadrant(row.valence, row.arousal)
    qlabel, qcolor = QUADRANTS[q]
    return (
        f'<div class="song-card"><div class="role" style="color:{color}">{role}</div>'
        f'<div class="t">{html.escape(str(row.track_name))}</div>'
        f'<div class="a">{html.escape(str(row.artist_name))}</div>'
        f'<span class="chip" style="color:{qcolor}">{qlabel}</span>'
        f'<span class="coord">valence {row.valence:+.2f} · arousal {row.arousal:+.2f}</span></div>'
    )


c1, cmid, c2 = st.columns([10, 1, 10], vertical_alignment="center")
with c1:
    st.selectbox("Start song", valid_ids, key="orig", format_func=LABELS.get,
                 help="Type to search by title or artist.")
    st.markdown(song_card("Start here", ss.orig, ORANGE), unsafe_allow_html=True)
with cmid:
    st.button("⇄", on_click=swap, help="Swap start and end", **STRETCH)
with c2:
    st.selectbox("End song", valid_ids, key="dest", format_func=LABELS.get,
                 help="Type to search by title or artist.")
    st.markdown(song_card("End here", ss.dest, CYAN), unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# Step 2: generate
# --------------------------------------------------------------------------------------
st.markdown('<div class="section-title"><span class="n">02</span>Set the length</div>',
            unsafe_allow_html=True)
g1, g2 = st.columns([3, 1], vertical_alignment="bottom")
nsongs = g1.slider("Number of songs (including start and end)", 3, 15, value=7)
same = ss.orig == ss.dest
go = g2.button("Make my playlist", type="primary", **STRETCH, disabled=same)
if same:
    st.info("Start and end are the same song. Pick two different songs.")

params = dict(orig=ss.orig, dest=ss.dest, n=nsongs, metric=metric_name, k=neighbors_k, sets=sets_key)


def feature_smoothness(ds: SongDataset, ids: list) -> float:
    R = np.abs(ds.get_feats(ids).corr("pearson").to_numpy())
    tri = R[np.triu_indices_from(R, k=1)]
    tri = tri[~np.isnan(tri)]
    return float(tri.mean()) if len(tri) else float("nan")


if go:
    with st.spinner("Charting a path between moods…"):
        try:
            df = prodplay.makePlaylist(
                dataset, ss.orig, ss.dest, nsongs,
                score=METRICS[metric_name][0], neighbors=neighbors_k,
            )
        except Exception as e:  # keep the page alive on odd inputs
            st.error(f"Couldn't build a playlist for these settings ({type(e).__name__}). Try other songs or a larger K.")
            df = None
    if df is not None:
        df["id-deezer"] = df["id-deezer"].astype(int)
        df.insert(0, "#", range(1, len(df) + 1))
        pts = df[["valence", "arousal"]].to_numpy()
        steps = df["step"].to_numpy()[1:]
        direct = float(np.linalg.norm(pts[-1] - pts[0]))
        with np.errstate(all="ignore"):
            r = np.corrcoef(pts, rowvar=False)[0, 1]
        ss.result = dict(
            params=params, df=df,
            mood_smooth=float(abs(r)),
            evenness=float(np.var(steps * np.sqrt(2))),
            audio_smooth=feature_smoothness(dataset, df["id-deezer"].tolist()),
            length=float(steps.sum()), direct=direct,
        )

res = ss.result


# --------------------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------------------
def mood_map(path: pd.DataFrame | None) -> alt.LayerChart:
    xs, ys = alt.Scale(domain=[-2.1, 1.7], nice=False), alt.Scale(domain=[-2.8, 2.8], nice=False)
    bg = catalog.sample(min(6000, len(catalog)), random_state=7)
    layers = [
        alt.Chart(bg).mark_circle(size=10, opacity=0.18, color="#8A8F9E").encode(
            x=alt.X("valence:Q", scale=xs, title="Valence  (unpleasant → pleasant)", axis=alt.Axis(grid=False)),
            y=alt.Y("arousal:Q", scale=ys, title="Arousal  (calm → energetic)", axis=alt.Axis(grid=False)),
            tooltip=[alt.Tooltip("track_name:N", title="Title"), alt.Tooltip("artist_name:N", title="Artist")],
        ),
        alt.Chart(pd.DataFrame({"v": [0]})).mark_rule(color="#8A8F9E", opacity=0.35, strokeDash=[3, 4]).encode(x="v:Q"),
        alt.Chart(pd.DataFrame({"a": [0]})).mark_rule(color="#8A8F9E", opacity=0.35, strokeDash=[3, 4]).encode(y="a:Q"),
    ]
    corners = pd.DataFrame([
        {"v": 1.65, "a": 2.7, "t": QUADRANTS["happy"][0], "c": QUADRANTS["happy"][1], "al": "right"},
        {"v": -2.05, "a": 2.7, "t": QUADRANTS["tense"][0], "c": QUADRANTS["tense"][1], "al": "left"},
        {"v": -2.05, "a": -2.7, "t": QUADRANTS["sad"][0], "c": QUADRANTS["sad"][1], "al": "left"},
        {"v": 1.65, "a": -2.7, "t": QUADRANTS["calm"][0], "c": QUADRANTS["calm"][1], "al": "right"},
    ])
    for al in ("left", "right"):
        layers.append(alt.Chart(corners[corners.al == al]).mark_text(
            align=al, fontSize=13, fontWeight=600, opacity=0.9, font="Space Grotesk",
        ).encode(x="v:Q", y="a:Q", text="t:N", color=alt.Color("c:N", scale=None)))

    ends = catalog.loc[[ss.orig, ss.dest]].reset_index()
    ends["role"] = ["Start", "End"]
    ends["c"] = [ORANGE, CYAN]
    layers.append(alt.Chart(ends).mark_line(color="#C9CCD6", opacity=0.45, strokeDash=[6, 6], strokeWidth=1.5)
                  .encode(x="valence:Q", y="arousal:Q"))

    if path is None:
        layers += [
            alt.Chart(ends).mark_circle(size=320, opacity=1, stroke="#0E0F13", strokeWidth=2).encode(
                x="valence:Q", y="arousal:Q", color=alt.Color("c:N", scale=None),
                tooltip=["role:N", alt.Tooltip("track_name:N", title="Title"), alt.Tooltip("artist_name:N", title="Artist")],
            ),
            alt.Chart(ends).mark_text(dy=-20, fontSize=12, fontWeight=600, color="#ECECF1").encode(
                x="valence:Q", y="arousal:Q", text="role:N"),
        ]
    else:
        p = path.copy()
        p["c"] = step_colors(len(p))
        tips = [alt.Tooltip("#:Q", title="Step"), alt.Tooltip("title:N", title="Title"),
                alt.Tooltip("artist:N", title="Artist"),
                alt.Tooltip("valence:Q", format="+.2f"), alt.Tooltip("arousal:Q", format="+.2f")]
        layers += [
            alt.Chart(p).mark_line(color="#ECECF1", opacity=0.75, strokeWidth=2.5).encode(
                x="valence:Q", y="arousal:Q", order="#:Q"),
            alt.Chart(p).mark_circle(size=430, opacity=1, stroke="#0E0F13", strokeWidth=2).encode(
                x="valence:Q", y="arousal:Q", color=alt.Color("c:N", scale=None), tooltip=tips),
            alt.Chart(p).mark_text(fontSize=11, fontWeight=700, color="#0E0F13").encode(
                x="valence:Q", y="arousal:Q", text="#:Q", tooltip=tips),
        ]
    return alt.layer(*layers).properties(height=520).configure_view(strokeWidth=0).configure_axis(
        grid=False, labelColor="#8B8FA0", titleColor="#B9BCC8", domainColor="#3A3D48", tickColor="#3A3D48",
        titleFontWeight=500, titlePadding=10,
    ).configure(background="transparent")


def track_list(path: pd.DataFrame) -> str:
    rows = []
    for (_, r), c in zip(path.iterrows(), step_colors(len(path))):
        qlabel, qcolor = QUADRANTS[quadrant(r.valence, r.arousal)]
        rows.append(
            f'<div class="track"><div class="num" style="background:{c}">{r["#"]}</div>'
            f'<div class="meta"><div class="t">{html.escape(str(r.title))}</div>'
            f'<div class="a">{html.escape(str(r.artist))}'
            f'<span class="chip" style="color:{qcolor}">{qlabel}</span></div></div>'
            f'<a class="sp" href="https://open.spotify.com/track/{r["id-spotify"]}" target="_blank" '
            f'title="Open in Spotify">▶</a></div>'
        )
    return "".join(rows)


def feature_chart(path: pd.DataFrame, feats: list) -> alt.Chart:
    f = catalog.loc[path["id-deezer"], feats].reset_index(drop=True)
    f.columns = [AUDIO_FEATURES[c] for c in feats]
    f["#"] = path["#"].to_numpy()
    f["Valence (mood)"] = path["valence"].to_numpy()
    f["Arousal (mood)"] = path["arousal"].to_numpy()
    long = f.melt(id_vars="#", var_name="Feature", value_name="z")
    mood = ["Valence (mood)", "Arousal (mood)"]
    order = mood + [AUDIO_FEATURES[c] for c in feats]
    palette = ["#F2B134", "#E5533D", "#35C2D6", "#3FB59B", "#B48EF0", "#6C8FD0", "#F08A5D", "#C9CCD6", "#7AD37A"]
    base = alt.Chart(long).encode(
        x=alt.X("#:O", title="Step", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("z:Q", title="Standardized value (z-score)"),
        color=alt.Color("Feature:N", sort=order, scale=alt.Scale(domain=order, range=palette[:len(order)]),
                        legend=alt.Legend(orient="bottom", title=None, columns=3)),
        strokeDash=alt.condition(alt.FieldOneOfPredicate("Feature", mood), alt.value([5, 4]), alt.value([1, 0])),
        tooltip=["#:O", "Feature:N", alt.Tooltip("z:Q", format="+.2f")],
    )
    return (base.mark_line(strokeWidth=2.5, interpolate="monotone") + base.mark_circle(size=60, opacity=1)) \
        .properties(height=380).configure_view(strokeWidth=0).configure_axis(
            gridColor="#262833", labelColor="#8B8FA0", titleColor="#B9BCC8", domainColor="#3A3D48",
        ).configure_legend(labelColor="#B9BCC8").configure(background="transparent")


# --------------------------------------------------------------------------------------
# Step 3: results
# --------------------------------------------------------------------------------------
st.markdown('<div class="section-title"><span class="n">03</span>Your playlist</div>', unsafe_allow_html=True)

if res is None:
    st.markdown('<div class="section-hint">The dashed line is the direct route in mood space. '
                'Press <b>Make my playlist</b> to fill it in with real songs.</div>', unsafe_allow_html=True)
    st.altair_chart(mood_map(None), **STRETCH, theme=None)
else:
    df = res["df"]
    if res["params"] != params:
        st.caption("Settings changed since this playlist was made. Press **Make my playlist** to update it.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Songs", len(df))
    m2.metric("Mood smoothness", f"{res['mood_smooth']:.2f}",
              help="|Pearson r| between valence and arousal along the path (EvoMUSART 2024). "
                   "Closer to 1 = closer to a straight line.")
    m3.metric("Mood evenness", f"{res['evenness']:.3f}",
              help="Variance of step sizes in mood space. Closer to 0 = more evenly spaced steps.")
    m4.metric("Detour", f"{res['length'] / res['direct']:.2f}×" if res["direct"] > 0 else "–",
              help="Length of the path in mood space relative to the direct route.")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.altair_chart(mood_map(df), **STRETCH, theme=None)
    with right:
        players = st.toggle("Listen here with Spotify players", value=False,
                            help="Embeds Spotify's player for each track (30-second previews without a login).")
        if players:
            for sid in df["id-spotify"]:
                embed(f"https://open.spotify.com/embed/track/{sid}?theme=0", height=80)
        else:
            st.markdown(track_list(df), unsafe_allow_html=True)

    tab_feat, tab_export, tab_how = st.tabs(["Sound along the way", "Take it with you", "How it works"])
    with tab_feat:
        st.caption("How the music itself changes from step to step. Dashed lines are the mood path; "
                   f"audio smoothness for this playlist is **{res['audio_smooth']:.2f}** "
                   "(mean |r| between audio features, EvoMUSART 2024).")
        feats = st.multiselect("Features", list(AUDIO_FEATURES), default=["sp_energy", "sp_danceability", "sp_acousticness"],
                               format_func=AUDIO_FEATURES.get, label_visibility="collapsed")
        if feats:
            st.altair_chart(feature_chart(df, feats), **STRETCH, theme=None)
    with tab_export:
        e1, e2 = st.columns(2)
        with e1:
            st.markdown("**Spotify track links**")
            st.caption("Copy these, open a playlist in the Spotify desktop app and paste (Ctrl/⌘ V).")
            st.code("\n".join(f"https://open.spotify.com/track/{s}" for s in df["id-spotify"]), language=None)
        with e2:
            st.markdown("**Playlist data**")
            out = df[["#", "artist", "title", "valence", "arousal", "id-spotify", "id-deezer"]].round(4)
            st.dataframe(out, hide_index=True, **STRETCH)
            st.download_button("Download CSV", out.to_csv(index=False).encode(), "mood-dynamic-playlist.csv",
                               "text/csv", **STRETCH)
    with tab_how:
        h1, h2, h3 = st.columns(3)
        h1.markdown("**1 · Place every song on a mood map**  \nEach song has a valence (how pleasant) "
                    "and arousal (how energetic) rating from the Deezer Mood Detection dataset.")
        h2.markdown("**2 · Find mood neighbours**  \nAt each step we aim for the next evenly spaced point "
                    "toward your destination, and a KNN gathers the *K* songs closest to it.")
        h3.markdown("**3 · Pick the one that sounds right**  \nAmong those candidates, the song whose audio "
                    "features are closest to the ideal next sound wins, so transitions stay smooth.")
        st.markdown("**Read more**" + CITATIONS)

# --------------------------------------------------------------------------------------
# Footer
# --------------------------------------------------------------------------------------
st.markdown(
    '<div class="footer">Mood-Dynamic Playlist · '
    '<a href="https://soundbendor.org/" target="_blank">Soundbendor Lab</a>, Oregon State University · '
    '<a href="https://github.com/Soundbendor/productivity-playlist" target="_blank">Source on GitHub</a> · '
    'Algorithm and original demo by Shaurya Gaur. Track data © their owners; previews via Spotify.</div>',
    unsafe_allow_html=True,
)

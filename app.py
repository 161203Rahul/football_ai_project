import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Set page configuration
st.set_page_config(
    page_title="Football Match AI Predictor", page_icon="⚽", layout="wide"
)

# App Title & Header
st.title("⚽ Premier League Match Outcome Predictor")
st.markdown(
    "**STP Project in Artificial Intelligence & Machine Learning** | Powered by *Random Forest & Dynamic Elo Ratings*"
)
st.write("---")


# Load the trained model and dataset
@st.cache_resource
def load_assets():
    model = joblib.load("football_model.pkl")
    df = pd.read_csv("engineered_matches.csv")
    return model, df


try:
    model, df = load_assets()

    # Get unique team names sorted alphabetically
    teams = sorted(
        list(set(df["HomeTeam"].unique()).union(set(df["AwayTeam"].unique())))
    )

    # Sidebar: Model Performance Summary (Great for STP Viva!)
    st.sidebar.header("📊 Model Metrics")
    st.sidebar.info(
        """
    - **Algorithm:** Random Forest Classifier
    - **Training Data:** Premier League Matches
    - **Key Features:** Dynamic Elo Ratings, Form GD
    - **Target:** Home Win Probability
    """
    )

    # UI: Match Selection Layout
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🏠 Home Team")
        home_team = st.selectbox(
            "Select Home Team", teams, index=teams.index("Arsenal")
        )

        # Get latest known Elo and Form for the home team from dataset
        latest_home = df[df["HomeTeam"] == home_team].iloc[-1]
        home_elo = st.number_input(
            "Home Team Elo Rating",
            value=float(round(latest_home["HomeElo"], 1)),
        )
        home_form = st.slider(
            "Home Recent Form (Avg Goal Diff in last 4 matches)",
            -3.0,
            3.0,
            float(round(latest_home["Home_RecentForm_GD"], 1)),
            0.1,
        )

    with col2:
        st.subheader("✈️ Away Team")
        # Default to a different team
        away_default = (
            "Chelsea"
            if home_team != "Chelsea"
            else ("Liverpool" if "Liverpool" in teams else teams[1])
        )
        away_team = st.selectbox(
            "Select Away Team", teams, index=teams.index(away_default)
        )

        # Get latest known Elo and Form for the away team from dataset
        latest_away = df[df["AwayTeam"] == away_team].iloc[-1]
        away_elo = st.number_input(
            "Away Team Elo Rating",
            value=float(round(latest_away["AwayElo"], 1)),
        )
        away_form = st.slider(
            "Away Recent Form (Avg Goal Diff in last 4 matches)",
            -3.0,
            3.0,
            float(round(latest_away["Away_RecentForm_GD"], 1)),
            0.1,
        )

    st.write("---")

    # Prediction Action
    if st.button("🔮 Predict Match Outcome", use_container_width=True):
        if home_team == away_team:
            st.error("⚠️ Home Team and Away Team cannot be the same!")
        else:
            elo_diff = home_elo - away_elo

            # Prepare feature input matching model columns:
            # ['HomeElo', 'AwayElo', 'EloDiff', 'Home_RecentForm_GD', 'Away_RecentForm_GD']
            input_features = np.array(
                [[home_elo, away_elo, elo_diff, home_form, away_form]]
            )

            # Predict probability
            probabilities = model.predict_proba(input_features)[0]
            not_home_win_prob = probabilities[0] * 100
            home_win_prob = probabilities[1] * 100

            st.subheader("📈 Prediction Results")

            res_col1, res_col2 = st.columns(2)

            with res_col1:
                st.metric(
                    label=f"🏠 {home_team} Win Probability",
                    value=f"{home_win_prob:.1f}%",
                )
                st.progress(int(home_win_prob))

            with res_col2:
                st.metric(
                    label=f"✈️ Draw / {away_team} Win Probability",
                    value=f"{not_home_win_prob:.1f}%",
                )
                st.progress(int(not_home_win_prob))

            # Summary banner
            if home_win_prob >= 55:
                st.success(
                    f"**Verdict:** High probability of a win for **{home_team}** based on Elo superiority and home advantage."
                )
            elif home_win_prob <= 40:
                st.warning(
                    f"**Verdict:** **{away_team}** is favored to take points (Draw or Away Win)."
                )
            else:
                st.info(
                    "**Verdict:** Closely contested match! Very balanced odds."
                )

except FileNotFoundError:
    st.error(
        "Required files (`football_model.pkl` or `engineered_matches.csv`) not found. Make sure you ran steps 1, 2, and 3 first!"
    )
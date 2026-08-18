from collections import defaultdict
import numpy as np
import pandas as pd

print("Engineering features for the AI model...")

# 1. Load the matches data
df = pd.read_csv("matches.csv")
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
df = df.sort_values("Date").reset_index(drop=True)

# 2. Setup Elo Rating System
INITIAL_ELO = 1500.0
K_FACTOR = 20.0
HOME_ADVANTAGE = 50.0  # Extra points for playing at home

elo_ratings = defaultdict(lambda: INITIAL_ELO)

home_elo_list = []
away_elo_list = []

for _, row in df.iterrows():
    h_team = row["HomeTeam"]
    a_team = row["AwayTeam"]

    r_h = elo_ratings[h_team]
    r_a = elo_ratings[a_team]

    # Store ratings BEFORE the game starts
    home_elo_list.append(r_h)
    away_elo_list.append(r_a)

    # Win probability formula (Elo math)
    exp_h = 1.0 / (1.0 + 10.0 ** ((r_a - (r_h + HOME_ADVANTAGE)) / 400.0))
    exp_a = 1.0 - exp_h

    # Match outcome: 1 = Home Win, 0.5 = Draw, 0 = Loss
    if row["FTR"] == "H":
        actual_h, actual_a = 1.0, 0.0
    elif row["FTR"] == "D":
        actual_h, actual_a = 0.5, 0.5
    else:
        actual_h, actual_a = 0.0, 1.0

    # Update Elo points after the game
    elo_ratings[h_team] += K_FACTOR * (actual_h - exp_h)
    elo_ratings[a_team] += K_FACTOR * (actual_a - exp_a)

df["HomeElo"] = home_elo_list
df["AwayElo"] = away_elo_list
df["EloDiff"] = df["HomeElo"] - df["AwayElo"]

# 3. Target label: 1 if Home Win, 0 otherwise
df["Target_HomeWin"] = (df["FTR"] == "H").astype(int)

# 4. Calculate Rolling Goal Difference (Last 4 games)
team_history = defaultdict(list)


def get_recent_form(team, match_date, n=4):
    past_games = [g for g in team_history[team] if g["date"] < match_date]
    if len(past_games) == 0:
        return 0.0
    recent = past_games[-n:]
    return float(np.mean([g["gd"] for g in recent]))


home_form, away_form = [], []

for _, row in df.iterrows():
    d = row["Date"]
    h, a = row["HomeTeam"], row["AwayTeam"]

    home_form.append(get_recent_form(h, d))
    away_form.append(get_recent_form(a, d))

    # Save today's result into team history
    team_history[h].append({"date": d, "gd": row["FTHG"] - row["FTAG"]})
    team_history[a].append({"date": d, "gd": row["FTAG"] - row["FTHG"]})

df["Home_RecentForm_GD"] = home_form
df["Away_RecentForm_GD"] = away_form

# 5. Save the engineered dataset
df.to_csv("engineered_matches.csv", index=False)

print(" Features engineered successfully!")
print(f"Saved dataset with shape: {df.shape}")
print("\nSample engineered features:")
print(
    df[
        [
            "HomeTeam",
            "AwayTeam",
            "HomeElo",
            "AwayElo",
            "EloDiff",
            "Home_RecentForm_GD",
            "Target_HomeWin",
        ]
    ].head()
)
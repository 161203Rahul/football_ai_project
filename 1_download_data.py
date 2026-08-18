import io
import pandas as pd
import requests

print("Downloading Premier League match data...")

# Download data for the 2023-2024 season
url = "https://www.football-data.co.uk/mmz4281/2324/E0.csv"
response = requests.get(url)

# Read directly into a Pandas DataFrame
df = pd.read_csv(io.StringIO(response.text))

# Keep only the columns we need
columns_needed = [
    "Date",
    "HomeTeam",
    "AwayTeam",
    "FTHG",  # Full Time Home Goals
    "FTAG",  # Full Time Away Goals
    "FTR",  # Full Time Result (H=Home Win, D=Draw, A=Away Win)
    "HS",  # Home Shots
    "AS",  # Away Shots
    "HST",  # Home Shots on Target
    "AST",  # Away Shots on Target
]

df_clean = df[columns_needed].dropna()

# Save locally to your project folder
df_clean.to_csv("matches.csv", index=False)

print(" Download complete!")
print(f"Total matches saved: {len(df_clean)}")
print("\nFirst 5 rows:")
print(df_clean.head())
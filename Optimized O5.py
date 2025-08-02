
import undetected_chromedriver as uc
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
import time
import re
import shap
import matplotlib.pyplot as plt
from nba_api.stats.endpoints import playergamelog
from nba_api.stats.static import players
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss

def scrape_players_by_delta(threshold=1.5, top_n=3):
    print("\n🔍 Step 1: Scanning for mispriced props with high delta...")
    options = uc.ChromeOptions()
    options.add_argument("--headless")
    driver = uc.Chrome(options=options)
    url = "https://www.bettingpros.com/nba/picks/underdog/"
    driver.get(url)
    time.sleep(8)
    soup = BeautifulSoup(driver.page_source, "html.parser")
    driver.quit()

    table = soup.find("table")
    if not table:
        raise ValueError("Props table not found on the page.")

    rows = table.find_all("tr")[1:]
    props = []

    for row in rows:
        cols = row.find_all("td")
        if len(cols) < 4:
            continue
        player_raw = cols[0].text.strip()
        player = re.sub(r"[A-Z]-\s+[A-Z]{2,}\s+@\s+[A-Z]{2,}", "", player_raw).strip()
        stat_type = cols[1].text.strip()
        line_text = cols[2].text.strip()
        proj_text = cols[3].text.strip()

        line_match = re.search(r"[\d\.]+", line_text)
        proj_match = re.search(r"[\d\.]+", proj_text)

        if line_match and proj_match:
            line = float(line_match.group())
            proj = float(proj_match.group())
            delta = abs(proj - line)
            if delta >= threshold:
                props.append({
                    "player": player,
                    "stat_type": stat_type,
                    "line": line,
                    "proj": proj,
                    "delta": proj - line
                })

    df = pd.DataFrame(props)
    df = df.drop_duplicates(subset=["player", "stat_type"])
    df = df.sort_values("delta", ascending=False).head(top_n)
    players_list = df["player"].unique().tolist()
    print(f"Identified top {top_n} players with delta >= {threshold}")
    return df, players_list

def fetch_game_logs(players_list):
    print("\n📦 Step 2: Downloading player game history across multiple seasons...")
    all_data = []
    seasons = ["2024-25", "2023-24", "2022-23"]
    for player_name in players_list:
        try:
            player_id = [p["id"] for p in players.find_players_by_full_name(player_name) if p["full_name"] == player_name]
            if not player_id:
                continue
            for season in seasons:
                gamelog = playergamelog.PlayerGameLog(player_id=player_id[0], season=season, season_type_all_star="Regular Season")
                df = gamelog.get_data_frames()[0]
                df["player"] = player_name
                df["season"] = season
                all_data.append(df)
        except Exception as e:
            print(f"Failed to get data for {player_name}: {e}")
    return pd.concat(all_data, ignore_index=True)

def extract_stat_column(row):
    stat_type = row['stat_type'].lower()
    if 'pts' in stat_type and 'reb' not in stat_type and 'ast' not in stat_type:
        return 'PTS'
    elif 'reb' in stat_type and 'pts' not in stat_type and 'ast' not in stat_type:
        return 'REB'
    elif 'ast' in stat_type and 'pts' not in stat_type and 'reb' not in stat_type:
        return 'AST'
    else:
        return 'PRA'

def engineer_features(df, props_df):
    print("\n🧮 Step 3: Building and cleaning features for model training...")
    df = df.rename(columns={"MIN": "minutes"})
    df = df[["player", "season", "MATCHUP", "minutes", "PTS", "REB", "AST", "FGA", "FTA"]]
    df["opponent"] = df["MATCHUP"].apply(lambda x: x.split(" ")[-1] if isinstance(x, str) else "UNK")
    df["home"] = df["MATCHUP"].apply(lambda x: 0 if "@" in x else 1)

    props_df["stat_target"] = props_df.apply(extract_stat_column, axis=1)
    merged = df.merge(props_df, on="player", how="inner")

    merged["actual"] = merged.apply(lambda row: row[row["stat_target"]] if row["stat_target"] != "PRA"
                                    else row["PTS"] + row["REB"] + row["AST"], axis=1)
    merged["label"] = (merged["actual"] > merged["line"]).astype(int)

    for stat in ["minutes", "PTS", "REB", "AST"]:
        for window in [5, 10]:
            merged[f"{stat}_avg_{window}"] = merged.groupby("player")[stat].transform(lambda x: x.rolling(window=window, min_periods=2).mean())
            merged[f"{stat}_std_{window}"] = merged.groupby("player")[stat].transform(lambda x: x.rolling(window=window, min_periods=2).std())
        merged[f"{stat}_season_avg"] = merged.groupby("player")[stat].transform(lambda x: x.expanding().mean())

    merged["usage"] = (merged["FGA"] + 0.44 * merged["FTA"]) / merged["minutes"].replace(0, np.nan)
    merged["usage"] = merged["usage"].fillna(0)
    merged = merged.dropna(subset=["line", "proj", "delta", "label", "actual"])

    print("\n🔎 Preview of engineered data:")
    print(merged[["player", "season", "stat_type", "stat_target", "actual", "line", "label"]].head())

    return merged, props_df

def train_models_cv(df, props_df):
    print("\n🤖 Step 4: Training and scoring today's props...")
    feature_cols = [col for col in df.columns if "avg" in col or "std" in col] + ["line", "proj", "delta", "home", "usage"]
    df = df.fillna(0)
    scaler = StandardScaler()
    X = df[feature_cols]
    y = df["label"]
    X_scaled = scaler.fit_transform(X)

    rf = RandomForestClassifier(n_estimators=250, random_state=42)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probs = cross_val_predict(rf, X_scaled, y, cv=skf, method="predict_proba")[:, 1]

    df["rf_prob"] = probs
    df["prediction"] = (probs >= 0.5).astype(int)
    df["confidence"] = np.abs(probs - 0.5)

    print("✅ RF Stratified Accuracy:", round(accuracy_score(y, df["prediction"]), 2), "| Log Loss:", round(log_loss(y, probs), 2))

    # Score only the latest game per player and merge with props
    latest_games = df.sort_values("season").groupby(["player", "stat_target"]).tail(1)
    output = latest_games[["player", "stat_type", "stat_target", "line", "proj", "rf_prob", "prediction"]]
    output = output.sort_values("rf_prob", ascending=False).head(3)
    output.to_csv("top3_model_predictions.csv", index=False)
    print("📁 Saved top 3 predictions for today's props to top3_model_predictions.csv")

    print("\n📈 SHAP Feature Importance (Logistic Regression)")
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_scaled, y)
    explainer = shap.Explainer(lr, X_scaled)
    shap_values = explainer(X_scaled)
    shap.summary_plot(shap_values, features=X, feature_names=feature_cols, plot_type="bar")

def main():
    props_df, players_list = scrape_players_by_delta()
    game_logs = fetch_game_logs(players_list)
    feats_df, cleaned_props_df = engineer_features(game_logs, props_df)
    train_models_cv(feats_df, cleaned_props_df)

if __name__ == "__main__":
    main()

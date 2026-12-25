"""Shared code for my Refresh / Content Opportunity lane.

Decision moment = 30 days before the snapshot.
Features use only what was known then (days 31-90 back).
The label uses only the 30 days after it.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "work" / "outputs"
FIG = ROOT / "work" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
MIN_IMPRESSIONS = 100  # in the 30 days before the decision
SEED = 42


def load_lane():
    """One row = one visible page at the decision moment."""
    raw = pd.read_csv(ROOT / "data" / "raw" / "content_refresh_anonymized.csv")
    early = raw["impressions_90d"] - raw["impressions_last_30d"] - raw["impressions_prev_30d"]
    df = pd.DataFrame({
        "content_id": raw["content_id"],
        "client_id": raw["client_id"],
        "impr_before": early,                         # days 61-90 back
        "impr_recent": raw["impressions_prev_30d"],   # days 31-60 back
        "clicks_recent": raw["clicks_prev_30d"],
        "sessions_recent": raw["sessions_prev_30d"],
        "age_days": raw["content_age_days"] - 30,     # age at the decision moment
        "word_count": raw["word_count"].fillna(0),
        "search_volume": raw["search_volume"].fillna(0),
        "competition": raw["competition"].fillna(0),
        "cpc": raw["cpc"].fillna(0),
        "content_type": raw["content_type"].fillna("unknown"),
        "main_intent": raw["main_intent"].fillna("unknown"),
        "impr_after": raw["impressions_last_30d"],    # OUTCOME: label only, never a feature
    })
    df = df[df["impr_recent"] >= MIN_IMPRESSIONS].reset_index(drop=True)
    df["change_so_far"] = df["impr_recent"] / (df["impr_before"] + 1) - 1
    df["will_decline"] = (df["impr_after"] < 0.8 * df["impr_recent"]).astype(int)
    return df


def features(df):
    """Model inputs. Everything here was known at the decision moment."""
    X = pd.DataFrame({
        "log_impr_recent": np.log1p(df["impr_recent"]),
        "log_impr_before": np.log1p(df["impr_before"]),
        "momentum": np.log((df["impr_recent"] + 1) / (df["impr_before"] + 1)),
        "log_clicks_recent": np.log1p(df["clicks_recent"]),
        "log_sessions_recent": np.log1p(df["sessions_recent"]),
        "ctr_recent": df["clicks_recent"] / df["impr_recent"] * 100,
        "age_days": df["age_days"],
        "word_count": df["word_count"],
        "log_search_volume": np.log1p(df["search_volume"]),
        "competition": df["competition"],
        "cpc": df["cpc"],
    })
    dummies = pd.get_dummies(df[["content_type", "main_intent"]], dtype=float)
    return pd.concat([X, dummies], axis=1)


def rule_score(df):
    """Baseline: page already lost more than 20%; rank by impressions lost."""
    slipping = df["change_so_far"] < -0.2
    return (df["impr_before"] - df["impr_recent"]).where(slipping, 0)


def models():
    return {
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "random forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=25, n_jobs=-1, random_state=SEED),
    }


def out_of_fold(model, X, df, split="client"):
    """Score every page with a model that never trained on it (or on its client)."""
    cv = GroupKFold(5) if split == "client" else KFold(5, shuffle=True, random_state=SEED)
    return cross_val_predict(model, X, df["will_decline"], cv=cv,
                             groups=df["client_id"], method="predict_proba")[:, 1]


def precision_at(scores, y, k):
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")[:k]
    return float(np.asarray(y)[order].mean())


def capped_top(df, scores, k=50, per_client=5):
    """Top k pages, at most per_client from any one client."""
    ranked = df.assign(score=np.asarray(scores, dtype=float)).sort_values(
        "score", ascending=False, kind="stable")
    return ranked[ranked.groupby("client_id").cumcount() < per_client].head(k)

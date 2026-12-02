from pathlib import Path

import numpy as np
import pandas as pd

TARGET_SHARE = 0.5
N_PRE_WEEKS = 6
N_POST_WEEKS = 6

def make_subscribers(n, rng):
    region = rng.choice(
        ["Astana", "Almaty", "Shymkent", "Karaganda", "Other"],
        size=n,
        p=[0.17, 0.25, 0.12, 0.08, 0.38],
    )
    segment = rng.choice(["low", "mid", "high"], size=n, p=[0.45, 0.40, 0.15])
    tariff = rng.choice(["start", "optimal", "premium"], size=n, p=[0.5, 0.35, 0.15])
    age_group = rng.choice(["18-24", "25-34", "35-49", "50+"], size=n, p=[0.2, 0.35, 0.3, 0.15])
    tenure_months = np.clip(rng.gamma(shape=2.2, scale=14, size=n), 1, 180).round().astype(int)

    seg_mult = pd.Series(segment).map({"low": 0.55, "mid": 1.0, "high": 2.1}).to_numpy()
    tariff_mult = pd.Series(tariff).map({"start": 0.8, "optimal": 1.0, "premium": 1.5}).to_numpy()
    baseline = 900 * seg_mult * tariff_mult * rng.lognormal(0, 0.25, size=n)

    return pd.DataFrame(
        {
            "subscriber_id": np.arange(1, n + 1),
            "region": region,
            "segment": segment,
            "tariff": tariff,
            "age_group": age_group,
            "tenure_months": tenure_months,
            "baseline_weekly_revenue": baseline.round(2),
        }
    )

def assign_group(subs, rng):
    n = len(subs)
    subs["group"] = np.where(rng.random(n) < TARGET_SHARE, "target", "control")
    return subs
def assign_adoption(subs, rng):
    n = len(subs)
    logit = (
        -1.6
        + 0.6 * (subs["segment"] == "mid")
        + 0.3 * (subs["segment"] == "high")
        + 0.5 * subs["age_group"].isin(["18-24", "25-34"])
        - 0.012 * subs["tenure_months"]
    )
    p_adopt = 1 / (1 + np.exp(-logit))
    adopt = (rng.random(n) < p_adopt) & (subs["group"] == "target")
    subs["activated"] = adopt.astype(int)
    return subs

def assign_effect(subs, rng):
    n = len(subs)
    seg_effect = subs["segment"].map({"low": 180, "mid": 420, "high": 150}).to_numpy()
    tenure_effect = -1.2 * (subs["tenure_months"].to_numpy() - 30)
    tau = np.clip(seg_effect + tenure_effect + rng.normal(0, 40, size=n), 0, None)
    subs["true_weekly_effect_if_treated"] = tau.round(2)
    return subs

def make_weekly(subs, rng):
    n = len(subs)
    weeks = np.arange(-N_PRE_WEEKS, N_POST_WEEKS)
    base = subs["baseline_weekly_revenue"].to_numpy()
    adopted = subs["activated"].to_numpy()
    tau = subs["true_weekly_effect_if_treated"].to_numpy()
    indiv = rng.normal(0, 0.12, size=n)

    frames = []
    for w in weeks:
        seasonal = 1 + 0.04 * np.sin(2 * np.pi * (w + 6) / 12) + 0.003 * w
        noise = rng.normal(0, 0.10, size=n)
        rev = base * seasonal * (1 + indiv + noise)
        if w >= 0:
            ramp = min(1.0, (w + 1) / 2)
            rev = rev + adopted * tau * ramp
        rev = np.clip(rev, 0, None)
        frames.append(
            pd.DataFrame(
                {
                    "subscriber_id": subs["subscriber_id"].to_numpy(),
                    "week": w,
                    "period": "post" if w >= 0 else "pre",
                    "revenue": rev.round(2),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    subs = make_subscribers(100_000, rng)
    subs = assign_group(subs, rng)
    subs = assign_adoption(subs, rng)
    subs = assign_effect(subs, rng)
    weekly = make_weekly(subs, rng)

    public_cols = [
        "subscriber_id", "region", "segment", "tariff", "age_group",
        "tenure_months", "baseline_weekly_revenue", "group", "activated",
    ]



    Path("data").mkdir(exist_ok=True)
    subs[public_cols].to_csv("data/subscribers.csv", index=False)
    weekly.to_csv("data/weekly_revenue.csv.gz", index=False, compression="gzip")

    ramp_avg = np.mean([min(1.0, (w + 1) / 2) for w in range(N_POST_WEEKS)])
    truth = subs[["subscriber_id", "activated", "true_weekly_effect_if_treated"]].copy()
    truth["true_effect_post_avg"] = (
        truth["activated"] * truth["true_weekly_effect_if_treated"] * ramp_avg
    ).round(2)
    truth.to_csv("data/ground_truth.csv", index=False)

    print("Строк недельной выручки:", len(weekly))
    check = weekly.merge(subs[["subscriber_id", "group"]], on="subscriber_id")
    print(check.groupby(["group", "period"])["revenue"].mean().round(1))
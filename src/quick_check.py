import pandas as pd

subs = pd.read_csv("data/subscribers.csv")
weekly = pd.read_csv("data/weekly_revenue.csv.gz")

per_sub = weekly.pivot_table(index="subscriber_id", columns="period", values="revenue", aggfunc="mean")
per_sub["delta"] = per_sub["post"] - per_sub["pre"]
df = subs.merge(per_sub, on="subscriber_id")

by_group = df.groupby("group")["delta"].mean()
print(by_group.round(2))

naive = by_group["target"]
did = by_group["target"] - by_group["control"]
print("Наивная оценка (только target, до/после):", round(naive, 2))
print("Правильная оценка (target минус control):", round(did, 2))
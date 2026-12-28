import pandas as pd

df = pd.read_csv("results/predictions.csv", encoding="utf-8")
n = len(df)
a_ok = int(df["correct_A"].sum())
b_ok = int(df["correct_B"].sum())

print(f"Total examples: {n}")
print(f"Method A (MultinomialNB): {a_ok}/{n} ({a_ok / n * 100:.2f}%)")
print(f"Method B (LogisticRegression): {b_ok}/{n} ({b_ok / n * 100:.2f}%)")
print(f"Difference (B - A): {(b_ok - a_ok) / n * 100:+.2f} p.p.")
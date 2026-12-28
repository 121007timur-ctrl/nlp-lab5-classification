import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

for folder in ["data", "results", "plots"]:
    os.makedirs(folder, exist_ok=True)

CATEGORIES = [
    "comp.graphics",
    "rec.sport.hockey",
    "sci.med",
    "talk.politics.misc",
]


train_data = fetch_20newsgroups(
    subset="train", categories=CATEGORIES, remove=("headers", "footers", "quotes")
)
test_data = fetch_20newsgroups(
    subset="test", categories=CATEGORIES, remove=("headers", "footers", "quotes")
)


test_ids = [f"T{i+1:04d}" for i in range(len(test_data.data))]
test_labels = [train_data.target_names[y] for y in test_data.target]

df_test = pd.DataFrame({
    "id": test_ids,
    "text": [t.replace("\n", " ").strip() for t in test_data.data],
    "true_label": test_labels,
})
df_test.to_csv("data/test_data.csv", index=False, encoding="utf-8")

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    max_features=10000,
)
X_train = vectorizer.fit_transform(train_data.data)
X_test = vectorizer.transform(test_data.data)


model_a = MultinomialNB(alpha=1.0)
model_a.fit(X_train, train_data.target)
pred_a_idx = model_a.predict(X_test)
pred_a = [train_data.target_names[y] for y in pred_a_idx]

model_b = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
model_b.fit(X_train, train_data.target)
pred_b_idx = model_b.predict(X_test)
pred_b = [train_data.target_names[y] for y in pred_b_idx]


df_res = pd.DataFrame({
    "id": test_ids,
    "text_snippet": [t[:160] for t in df_test["text"]],
    "true_label": test_labels,
    "pred_A_nb": pred_a,
    "pred_B_lr": pred_b,
    "correct_A": [int(p == t) for p, t in zip(pred_a, test_labels)],
    "correct_B": [int(p == t) for p, t in zip(pred_b, test_labels)],
})
df_res.to_csv("results/predictions.csv", index=False, encoding="utf-8")


n_total = len(df_res)
correct_a = int(df_res["correct_A"].sum())
correct_b = int(df_res["correct_B"].sum())
acc_a = correct_a / n_total * 100
acc_b = correct_b / n_total * 100
diff_pp = acc_b - acc_a

both_correct = int(((df_res["correct_A"] == 1) & (df_res["correct_B"] == 1)).sum())
only_a = int(((df_res["correct_A"] == 1) & (df_res["correct_B"] == 0)).sum())
only_b = int(((df_res["correct_A"] == 0) & (df_res["correct_B"] == 1)).sum())
both_wrong = int(((df_res["correct_A"] == 0) & (df_res["correct_B"] == 0)).sum())

df_summary = pd.DataFrame([
    {"method": "A: MultinomialNB", "correct": correct_a, "total": n_total, "accuracy_pct": round(acc_a, 2)},
    {"method": "B: LogisticRegression", "correct": correct_b, "total": n_total, "accuracy_pct": round(acc_b, 2)},
])
df_summary.to_csv("results/summary.csv", index=False, encoding="utf-8")


plt.figure(figsize=(7, 4.5))
methods = ["Наивный Байес (А)", "Логистическая регрессия (Б)"]
scores = [acc_a, acc_b]
bars = plt.bar(methods, scores, color=["#4C72B0", "#55A868"], width=0.5)
plt.ylabel("Точность классификации, %")
plt.title(f"Сравнение точности классификаторов (N = {n_total})")
plt.ylim(0, 100)
for bar, score in zip(bars, scores):
    plt.text(bar.get_x() + bar.get_width() / 2, score + 1.5, f"{score:.2f}%", ha="center", fontweight="bold")
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("plots/comparison.png", dpi=300)
plt.close()


print("=== SUMMARY ===")
print(f"Train size: {len(train_data.data)}, Test size: {n_total}")
print("Test class distribution:", df_test["true_label"].value_counts().to_dict())
print(f"Method A (NB): {correct_a}/{n_total} ({acc_a:.2f}%)")
print(f"Method B (LR): {correct_b}/{n_total} ({acc_b:.2f}%)")
print(f"Difference (B - A): {diff_pp:+.2f} p.p.")
print(f"Both correct: {both_correct}, Only A: {only_a}, Only B: {only_b}, Both wrong: {both_wrong}")

print("\n=== EXAMPLES: ONLY B CORRECT ===")
print(df_res[(df_res["correct_A"] == 0) & (df_res["correct_B"] == 1)][["id", "true_label", "pred_A_nb", "pred_B_lr", "text_snippet"]].head(3).to_string(index=False))

print("\n=== EXAMPLES: ONLY A CORRECT ===")
print(df_res[(df_res["correct_A"] == 1) & (df_res["correct_B"] == 0)][["id", "true_label", "pred_A_nb", "pred_B_lr", "text_snippet"]].head(3).to_string(index=False))

print("\n=== EXAMPLES: BOTH WRONG ===")
print(df_res[(df_res["correct_A"] == 0) & (df_res["correct_B"] == 0)][["id", "true_label", "pred_A_nb", "pred_B_lr", "text_snippet"]].head(3).to_string(index=False))
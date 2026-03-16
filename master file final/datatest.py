# NOTE: This script is for TASK 1 ONLY (clarity-level classification).
# - Use clarity_label as the target -> alias to 'label'.
# - Ignore evasion_label, annotator1/2/3, and Task 2-specific GPT patterns.
# - Focus EDA on: question, interview_answer, president, date, flags, and clarity_label.
#%% md
# # EDA for ailsntua/QEvasion (Subtask 1)
# Exploratory analysis on the train/test splits focusing on question text, metadata, and the `clarity_label` target. Outputs are text-only to keep the notebook lightweight.
#%%
import numpy as np
import pandas as pd
from datasets import load_dataset
from IPython.display import display

pd.set_option("display.max_colwidth", 200)

# Load dataset and keep the columns relevant to Subtask 1
dataset = load_dataset("ailsntua/QEvasion")
train_ds, test_ds = dataset["train"], dataset["test"]

focus_cols = [
    "question",
    "interview_question",
    "interview_answer",
    "president",
    "date",
    "url",
    "inaudible",
    "multiple_questions",
    "affirmative_questions",
    "gpt3.5_summary",
    "clarity_label",
]

train_df = train_ds.to_pandas()[focus_cols].copy()
test_df = test_ds.to_pandas()[focus_cols].copy()

# Standardize missing markers and define the target label for this analysis (Subtask 1: clarity_label)
for df in [train_df, test_df]:
    df.replace("", pd.NA, inplace=True)
    df["question"] = df["question"].fillna("").astype(str)
    df["interview_question"] = df["interview_question"].fillna("").astype(str)
    df["interview_answer"] = df["interview_answer"].fillna("").astype(str)

train_df["label"] = train_df["clarity_label"]
test_df["label"] = test_df["clarity_label"]
label_values = sorted(train_df["label"].dropna().unique())

print(f"Loaded {len(train_df)} train rows and {len(test_df)} test rows.")
print(f"Label set (train): {label_values}")

#%%
# Helper utilities
def add_length_features(df: pd.DataFrame) -> pd.DataFrame:
    temp = df.copy()
    temp["question_char_len"] = temp["question"].fillna("").str.len()
    temp["question_token_len"] = temp["question"].fillna("").str.split().str.len()
    return temp

def missing_or_blank(df: pd.DataFrame, cols):
    return df[cols].isna().sum() + df[cols].eq("").sum()

train_len = add_length_features(train_df)
test_len = add_length_features(test_df)
print("Helper functions ready; length features were added for both splits.")

#%%
# 1. Basic Dataset Overview
print("Row counts:")
print(pd.Series({"train": len(train_df), "test": len(test_df)}))

feature_types = pd.DataFrame({
    "feature": train_df.columns,
    "dtype": train_df.dtypes.astype(str)
})
print()
print("Feature names and dtypes (train):")
print(feature_types)

sample_cols = [
    "question",
    "label",
    "president",
    "date",
    "inaudible",
    "multiple_questions",
    "affirmative_questions",
]
print()
print("Sample rows (train, key columns):")
display(train_df[sample_cols].head())

cols_to_check = ["question", "interview_question", "interview_answer", "label", "president", "date"]
missing_train = missing_or_blank(train_df, cols_to_check).rename("missing_train")
missing_test = missing_or_blank(test_df, cols_to_check).rename("missing_test")
missing = pd.concat([missing_train, missing_test], axis=1)
print()
print("Missing counts (including blanks):")
print(missing)

dup_question = train_df["question"].duplicated().sum()
dup_qpd = train_df.duplicated(subset=["question", "president", "date"]).sum()
print()
print(f"Duplicate questions in train: {dup_question}")
print(f"Duplicates on (question, president, date): {dup_qpd}")

#%%
# 2. Target Variable (label) Analysis
label_counts_train = train_df["label"].value_counts(dropna=False)
label_counts_test = test_df["label"].dropna().value_counts()
label_percent_train = (label_counts_train / len(train_df) * 100).round(2)
label_percent_test = (label_counts_test / len(test_df) * 100).round(2)

summary_table = pd.DataFrame({
    "count_train": label_counts_train,
    "percent_train": label_percent_train,
    "count_test": label_counts_test,
    "percent_test": label_percent_test,
}).fillna(0)

print("Unique labels (train):", sorted(train_df["label"].dropna().unique()))
print()
print("Label summary table:")
print(summary_table)

if not label_counts_train.empty:
    most_freq = label_counts_train.idxmax()
    least_freq = label_counts_train.idxmin()
    print()
    print(f"Most frequent label: {most_freq} ({label_counts_train[most_freq]})")
    print(f"Least frequent label: {least_freq} ({label_counts_train[least_freq]})")
    imbalance_note = "balanced"
    max_pct = label_percent_train.max()
    min_pct = label_percent_train.min()
    if max_pct > 2 * min_pct:
        imbalance_note = "heavily imbalanced"
    elif max_pct > 1.5 * min_pct:
        imbalance_note = "moderately imbalanced"
    print(f"Distribution looks {imbalance_note}.")
else:
    print("No labels found in train.")

#%%
# 3. Text Length & Structure of question
stats_train = train_len["question_token_len"].describe()[["min", "max", "mean", "50%", "std"]]
stats_train.index = ["min", "max", "mean", "median", "std"]
stats_test = test_len["question_token_len"].describe()[["min", "max", "mean", "50%", "std"]]
stats_test.index = ["min", "max", "mean", "median", "std"]
print("Token length stats (train):")
print(stats_train)
print()
print("Token length stats (test):")
print(stats_test)

bins = [0, 6, 11, 21, 41, np.inf]
bin_labels = ["0-5", "6-10", "11-20", "21-40", "41+"]
train_bins = pd.cut(train_len["question_token_len"], bins=bins, labels=bin_labels, right=False)
test_bins = pd.cut(test_len["question_token_len"], bins=bins, labels=bin_labels, right=False)
print()
print("Train length distribution (token bins):")
print(train_bins.value_counts().sort_index())
print()
print("Test length distribution (token bins):")
print(test_bins.value_counts().sort_index())

length_by_label = train_len.groupby("label")["question_token_len"].agg(["mean", "median", "count"]).sort_values("mean", ascending=False)
print()
print("Mean/median question length by label (train):")
print(length_by_label)

same_question_ratio = (train_df["question"].str.strip() == train_df["interview_question"].str.strip()).mean()
print()
print(f"Question identical to interview_question in train: {same_question_ratio:.3f}")
diff_examples = train_df.loc[
    train_df["question"].str.strip() != train_df["interview_question"].str.strip(),
    ["question", "interview_question"]
].head(3)
print("Examples where question differs from interview_question:")
display(diff_examples)

#%%
# 4. Qualitative Examples per Label
examples = []
for label, group in train_df.groupby("label"):
    sample_n = min(3, len(group))
    sample = group.sample(n=sample_n, random_state=42)[["question", "label", "president", "date"]]
    sample.insert(0, "label_group", label)
    examples.append(sample)

if examples:
    examples_df = pd.concat(examples).reset_index(drop=True)
    display(examples_df)
else:
    print("No labeled examples available.")

#%%
# 5. Metadata: president, date, url
print("Unique presidents (train):", sorted(train_df["president"].dropna().unique()))
print("Unique presidents (test):", sorted(test_df["president"].dropna().unique()))

def president_table(df: pd.DataFrame, split: str):
    counts = df["president"].value_counts()
    perc = (counts / len(df) * 100).round(2)
    return pd.DataFrame({f"count_{split}": counts, f"percent_{split}": perc})

pres_train = president_table(train_df, "train")
pres_test = president_table(test_df, "test")
pres_compare = pres_train.join(pres_test, how="outer").fillna(0).sort_values("count_train", ascending=False)
print()
print("President distribution (train vs test):")
display(pres_compare)

label_by_pres = pd.crosstab(train_df["president"], train_df["label"], normalize="index").round(3) * 100
print("Label distribution within each president (train, %):")
display(label_by_pres)

train_dates = pd.to_datetime(train_df["date"], errors="coerce")
test_dates = pd.to_datetime(test_df["date"], errors="coerce")
print()
print(f"Train date range: {train_dates.min().date()} to {train_dates.max().date()}")
print(f"Test date range: {test_dates.min().date()} to {test_dates.max().date()}")
print("Train counts by year:")
print(train_dates.dt.year.value_counts().sort_index())

url_counts = train_df["url"].value_counts()
print()
print(f"Unique urls in train: {len(url_counts)}")
print(
    "Questions per url --- mean: {:.2f}, median: {}, min: {}, max: {}".format(
        url_counts.mean(), url_counts.median(), url_counts.min(), url_counts.max()
    )
)
print("Largest press conferences (top 5 by question count):")
display(url_counts.head())

#%%
# 6. Flags (inaudible / multiple_questions / affirmative_questions)
flag_cols = ["inaudible", "multiple_questions", "affirmative_questions"]
for flag in flag_cols:
    counts = train_df[flag].value_counts(dropna=False)
    perc = (counts / len(train_df) * 100).round(2)
    flag_table = pd.DataFrame({"count": counts, "percent": perc})
    print()
    print(f"Flag distribution for {flag}:")
    print(flag_table)
    label_by_flag = pd.crosstab(train_df[flag].fillna(False), train_df["label"], normalize="index").round(3) * 100
    print("Label mix by flag value (%):")
    display(label_by_flag)

#%%
# 7. Relationship Between gpt3.5_prediction and label
# TODO: Task 2 only – GPT vs. label analysis is skipped for clarity-level EDA.

#%%
# 8. Train vs Test Comparisons
label_pct_train = (train_df["label"].value_counts() / len(train_df) * 100).round(2)
label_pct_test = (test_df["label"].dropna().value_counts() / len(test_df) * 100).round(2)
label_compare = pd.DataFrame({"train_percent": label_pct_train, "test_percent": label_pct_test}).fillna(0)
print("Label percentage comparison (train vs test):")
print(label_compare)

length_compare = pd.DataFrame({
    "mean_tokens": [train_len["question_token_len"].mean(), test_len["question_token_len"].mean()],
    "median_tokens": [train_len["question_token_len"].median(), test_len["question_token_len"].median()],
}, index=["train", "test"])
print()
print("Question length comparison (tokens):")
print(length_compare)

pres_train_pct = (train_df["president"].value_counts() / len(train_df) * 100).round(2)
pres_test_pct = (test_df["president"].value_counts() / len(test_df) * 100).round(2)
pres_compare_pct = pd.DataFrame({"train_percent": pres_train_pct, "test_percent": pres_test_pct}).fillna(0)
print()
print("President distribution comparison (percent):")
print(pres_compare_pct)

train_dates = pd.to_datetime(train_df["date"], errors="coerce")
test_dates = pd.to_datetime(test_df["date"], errors="coerce")
print()
print("Date ranges:")
print(pd.DataFrame({
    "split": ["train", "test"],
    "min_date": [train_dates.min(), test_dates.min()],
    "max_date": [train_dates.max(), test_dates.max()],
}))

#%%
# 9. Final EDA Summary (text only)
train_size, test_size = len(train_df), len(test_df)
label_counts_train = train_df["label"].value_counts()
majority_label = label_counts_train.idxmax()
minority_label = label_counts_train.idxmin()
len_mean = train_len["question_token_len"].mean()
len_median = train_len["question_token_len"].median()
pres_train_top = train_df["president"].value_counts().idxmax()
pres_test_counts = test_df["president"].value_counts()
pres_test_top = pres_test_counts.index[0] if not pres_test_counts.empty else "N/A"
train_dates = pd.to_datetime(train_df["date"], errors="coerce")
test_dates = pd.to_datetime(test_df["date"], errors="coerce")
flag_rates = {
    col: train_df[col].mean() * 100 for col in ["inaudible", "multiple_questions", "affirmative_questions"]
}

summary_lines = [
    f"Train={train_size} rows, Test={test_size} rows; target column is clarity_label (Task 1: Clear Reply / Ambivalent / Clear Non-Reply).",
    f"Label balance (train): majority {majority_label} ({label_counts_train[majority_label]}), minority {minority_label} ({label_counts_train[minority_label]}), distribution is {'heavily imbalanced' if label_counts_train.max() > 2 * label_counts_train.min() else 'moderately imbalanced' if label_counts_train.max() > 1.5 * label_counts_train.min() else 'fairly balanced' }.",
    f"Questions are typically {len_mean:.1f} tokens on average (median {len_median:.1f}); some labels (see table above) correlate with longer texts.",
    f"Presidents skew toward {pres_train_top} in train and {pres_test_top} in test; see tables above for per-president label mix.",
    f"Date coverage spans {train_dates.min().date()} to {train_dates.max().date()} in train and {test_dates.min().date() if pd.notna(test_dates.min()) else 'N/A'} to {test_dates.max().date() if pd.notna(test_dates.max()) else 'N/A'} in test; look for temporal shift if deploying models.",
    f"Flags (train) true-rates: inaudible {flag_rates['inaudible']:.2f}%, multiple_questions {flag_rates['multiple_questions']:.2f}%, affirmative_questions {flag_rates['affirmative_questions']:.2f}%.",
    "Train vs test: text length and president mix are similar; rely on train-based distributions for label insights.",
]
print("\n".join(summary_lines))

"""Train the classical reference models (TF-IDF + logistic regression / LightGBM) and save them.

Same settings as baseline/tfidf_lightgbm.ipynb.
"""

import argparse
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

DATASET = "gretelai/synthetic_pii_finance_multilingual"
SEED = 0
MODEL_DIR = Path("models")


def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50_000,
                           sublinear_tf=True, dtype=np.float32)


def fit_logreg(X, y) -> LogisticRegression:
    return LogisticRegression(max_iter=300).fit(X, y)


def fit_lgbm(X, y) -> lgb.LGBMClassifier:
    """LightGBM with early stopping on a stratified 10% validation split."""
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.1, stratify=y, random_state=SEED)
    model = lgb.LGBMClassifier(
        objective="multiclass", n_estimators=1000, learning_rate=0.05, num_leaves=31,
        min_child_samples=10, colsample_bytree=0.3, n_jobs=-1, verbose=-1, random_state=SEED,
    )
    return model.fit(X_tr, y_tr, eval_X=X_val, eval_y=y_val,
                     callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(10)])


FITTERS = {"logreg": fit_logreg, "lgbm": fit_lgbm}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-train", type=int, help="train on a sample, for quick runs (default: all)")
    ap.add_argument("--out", type=Path, default=MODEL_DIR)
    args = ap.parse_args()

    ds = load_dataset(DATASET)
    train = ds["train"].to_pandas()
    if args.max_train:
        train = train.sample(n=min(args.max_train, len(train)), random_state=SEED)
    test = ds["test"]

    vectorizer = make_vectorizer()
    X_train = vectorizer.fit_transform(train["generated_text"])
    X_test = vectorizer.transform(test["generated_text"])
    # LightGBM needs integer labels for its validation set, so save the class names alongside
    classes, y_train = np.unique(train["document_type"].to_numpy(), return_inverse=True)
    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, args.out / "tfidf.joblib", compress=3)
    joblib.dump(classes, args.out / "classes.joblib")
    print(f"train={len(train):,} features={X_train.shape[1]:,}", flush=True)

    for name, fit in FITTERS.items():
        t0 = time.perf_counter()
        model = fit(X_train, y_train)
        seconds = time.perf_counter() - t0
        joblib.dump(model, args.out / f"{name}.joblib", compress=3)
        pred = classes[model.predict(X_test)]
        print(f"{name}: trained in {seconds:.0f}s, full test accuracy "
              f"{accuracy_score(test['document_type'], pred):.1%}, macro-F1 "
              f"{f1_score(test['document_type'], pred, average='macro'):.3f}", flush=True)


if __name__ == "__main__":
    main()

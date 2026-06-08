import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    log_loss,
    ConfusionMatrixDisplay
)
import warnings
warnings.filterwarnings("ignore")


def load_and_inspect(path):
    df = pd.read_csv(path)
    print("Shape:", df.shape)
    print("\nColumn dtypes:\n", df.dtypes)
    print("\nMissing values:\n", df.isnull().sum())
    print("\nClass distribution:\n", df["is_safe"].value_counts())
    return df


def preprocess(df):
    df = df.copy()

    for col in df.columns:
        if df[col].dtype == object and col != "is_safe":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[pd.to_numeric(df["is_safe"], errors="coerce").notnull()]
    df["is_safe"] = df["is_safe"].astype(int)

    for col in df.columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)

    X = df.drop("is_safe", axis=1)
    y = df["is_safe"]
    return X, y


def train_model(X_train, y_train):
    model = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test, feature_names):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = (y_pred == y_test).mean()
    auc = roc_auc_score(y_test, y_prob)
    ll = log_loss(y_test, y_prob)

    print(f"\nTest Accuracy : {acc:.4f}")
    print(f"ROC-AUC       : {auc:.4f}")
    print(f"Log-Loss      : {ll:.4f}")
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=["Not Safe", "Safe"]))

    plot_results(model, y_test, y_pred, y_prob, feature_names, auc)

    return acc, auc, ll


def plot_results(model, y_test, y_pred, y_prob, feature_names, auc):
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, 0])
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Not Safe", "Safe"])
    disp.plot(ax=ax1, colorbar=False, cmap="Blues")
    ax1.set_title("Confusion Matrix", fontsize=13, pad=10)

    ax2 = fig.add_subplot(gs[0, 1])
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    ax2.plot(fpr, tpr, color="#2563eb", lw=2, label=f"AUC = {auc:.3f}")
    ax2.plot([0, 1], [0, 1], color="#9ca3af", lw=1, linestyle="--")
    ax2.set_xlabel("False Positive Rate", fontsize=11)
    ax2.set_ylabel("True Positive Rate", fontsize=11)
    ax2.set_title("ROC Curve", fontsize=13, pad=10)
    ax2.legend(fontsize=10)

    ax3 = fig.add_subplot(gs[1, 0])
    coefs = model.coef_[0]
    sorted_idx = np.argsort(np.abs(coefs))[::-1]
    colors = ["#2563eb" if c > 0 else "#dc2626" for c in coefs[sorted_idx]]
    ax3.barh(
        [feature_names[i] for i in sorted_idx],
        coefs[sorted_idx],
        color=colors,
        edgecolor="white",
        height=0.6
    )
    ax3.axvline(0, color="black", linewidth=0.8)
    ax3.set_xlabel("Coefficient value", fontsize=11)
    ax3.set_title("Feature Coefficients (L2 Regularized)", fontsize=13, pad=10)
    ax3.invert_yaxis()

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.hist(y_prob[y_test == 0], bins=30, alpha=0.7, color="#f97316", label="Not Safe", density=True)
    ax4.hist(y_prob[y_test == 1], bins=30, alpha=0.7, color="#2563eb", label="Safe", density=True)
    ax4.axvline(0.5, color="black", linestyle="--", linewidth=1, label="Decision threshold")
    ax4.set_xlabel("Predicted probability", fontsize=11)
    ax4.set_ylabel("Density", fontsize=11)
    ax4.set_title("Predicted Probability Distribution", fontsize=13, pad=10)
    ax4.legend(fontsize=10)

    plt.suptitle("Water Quality Prediction — Logistic Regression", fontsize=15, fontweight="bold", y=1.01)
    plt.savefig("results.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("\nPlot saved as results.png")


def main():
    print("Loading dataset...")
    df = load_and_inspect("waterQuality1.csv")

    print("\nPreprocessing...")
    X, y = preprocess(df)
    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\nTraining Logistic Regression (L2)...")
    model = train_model(X_train_scaled, y_train)

    cv_scores = cross_val_score(model, scaler.transform(X), y, cv=5, scoring="roc_auc")
    print(f"\n5-Fold CV ROC-AUC: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

    print("\nEvaluating on test set...")
    evaluate(model, X_test_scaled, y_test, feature_names)


if __name__ == "__main__":
    main()

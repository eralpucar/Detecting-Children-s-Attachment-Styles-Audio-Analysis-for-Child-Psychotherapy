from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
import xgboost as xgb
import lightgbm as lgb

import pandas as pd



def prepare_features(X_train_raw, X_test_raw):
    """
    Extracts features from raw text data using TF-IDF vectorization and reduces dimensionality with PCA.

    Args:
        X_train_raw (array-like): Raw training text data.
        X_test_raw (array-like): Raw test text data.

    Returns:
        tuple: Transformed training and test features after PCA.
    """
    vectorizer = TfidfVectorizer()
    X_train_vec = vectorizer.fit_transform(X_train_raw)
    X_test_vec = vectorizer.transform(X_test_raw)

    pca = PCA(n_components=0.95)
    X_train_pca = pca.fit_transform(X_train_vec.toarray())
    X_test_pca = pca.transform(X_test_vec.toarray())

    return X_train_pca, X_test_pca


def get_class_weights(y_train):
    """
    Computes class weights for imbalanced datasets.

    Args:
        y_train (array-like): Training labels.

    Returns:
        dict: Class weights for each class.
    """
    weights = compute_class_weight('balanced', classes=[0, 1], y=y_train)
    return dict(zip([0, 1], weights))


def train_and_evaluate_models(X_train, y_train, X_test, y_test, class_weights):
    """
    Trains multiple classifiers and evaluates them on the test set. Prints evaluation metrics for each model and selects the best one based on F1 score.

    Args:
        X_train (array-like): Training features.
        y_train (array-like): Training labels.
        X_test (array-like): Test features.
        y_test (array-like): Test labels.
        class_weights (dict): Class weights for handling imbalance.
    """
    models = {
        "LogisticRegression": LogisticRegression(class_weight=class_weights),
        "SVM": SVC(class_weight=class_weights),
        "RandomForest": RandomForestClassifier(class_weight=class_weights),
        "DecisionTree": DecisionTreeClassifier(class_weight=class_weights),
        "KNN": KNeighborsClassifier(),
        "XGBoost": xgb.XGBClassifier(scale_pos_weight=class_weights[1]/class_weights[0]),
        "LightGBM": lgb.LGBMClassifier(class_weight=class_weights),
        "AdaBoost": AdaBoostClassifier(),
        "GradientBoosting": GradientBoostingClassifier()
    }

    best_f1 = 0
    best_model = None

    for name, model in models.items():
        print(f"\nTraining: {name}")
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        f1 = f1_score(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)

        print(f"Test Scores for {name}:")
        print(f"Accuracy:  {acc:.3f}")
        print(f"Precision: {prec:.3f}")
        print(f"Recall:    {rec:.3f}")
        print(f"F1 Score:  {f1:.3f}")

        if f1 > best_f1:
            best_f1 = f1
            best_model = model

    print(f"\nBest Model: {best_model.__class__.__name__} (F1: {best_f1:.3f})")

def main():
    """
    Loads the dataset, splits it into training and test sets, extracts features, computes class weights, and trains/evaluates multiple models.
    """
    data = pd.read_csv("Data/data.csv")
    X_train, X_test, y_train, y_test = train_test_split(data["text"], data["label"], test_size=0.2, stratify=data["label"])

    # Feature extraction (TF-IDF + PCA)
    X_train_pca, X_test_pca = prepare_features(X_train, X_test)

    # Compute class weights
    class_weights = get_class_weights(y_train)

    # Train and evaluate models
    train_and_evaluate_models(X_train_pca, y_train, X_test_pca, y_test, class_weights)

if __name__ == "__main__":
    main()
    
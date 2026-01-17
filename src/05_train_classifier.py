import joblib
from sklearn.linear_model import LogisticRegression
from config import MODELS_DIR

model_path = MODELS_DIR / "logistic_regression_model.joblib"

"""LOAD THE FROZEN TRAIN/TEST SPLIT"""
X_train, X_test, y_train, y_test = joblib.load(
    MODELS_DIR / "train_test_split.joblib"
)


"""INITIALIZE THE CLASSIFIER (EXPLICIT PARAMETERS)"""
classifier = LogisticRegression(
    max_iter=1000,
    n_jobs=-1
)


"""TRAIN THE MODEL"""
classifier.fit(X_train, y_train)
print("Classes learned:", classifier.classes_)


"""SAVE THE TRAINED MODEL"""
joblib.dump(classifier, model_path)
print("Model saved to:", model_path)


"""QUICK SANITY PREDICTION (NOT EVALUATION)"""
sample_preds = classifier.predict(X_test[:5])
print("Sample predictions:", sample_preds)


"""END-OF-SCRIPT MARKER"""
print("\nPhase 6 training complete.")
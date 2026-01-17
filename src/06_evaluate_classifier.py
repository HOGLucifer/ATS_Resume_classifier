import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from config import MODELS_DIR


"""LOAD FROZEN ARTIFCATS"""
# Load model
classifier = joblib.load(
    MODELS_DIR / "logistic_regression_model.joblib"
)

# Load data split
X_train, X_test, y_train, y_test = joblib.load(
    MODELS_DIR / "train_test_split.joblib"
)


"""GENERATE PREDICTIONS"""
y_pred = classifier.predict(X_test)


"""ACCURACY"""
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)


"""DETAILED CLASSIFICATION REPORT"""
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
report = classification_report(y_test, y_pred)


"""ACCURACY MATRIX"""
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)


"""SAVE EVALUATION RESULTS"""
evaluation_path = MODELS_DIR / "classification_metrics.txt"

with open(evaluation_path, "w") as f:
    f.write(f"Accuracy: {accuracy}\n\n")
    f.write("Classification Report:\n")
    f.write(str(classification_report(y_test, y_pred)))
    f.write("\nConfusion Matrix:\n")
    f.write(str(cm))

print("\nEvaluation saved to:", evaluation_path)


"""END-OF-SCRIPT MARKER"""
print("\nPhase 7 evaluation complete.")
from sklearn.metrics import accuracy_score, classification_report
from train import train   # ✅ SIMPLE IMPORT

def evaluate():
    print("Training model...")

    model, X_test, y_test = train()

    print("Testing model...")

    y_pred = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nReport:\n", classification_report(y_test, y_pred))
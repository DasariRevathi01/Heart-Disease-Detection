from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import joblib

from preprocess import load_data   # ✅ SIMPLE IMPORT

def train():
    (X_train, X_test, y_train, y_test), scaler = load_data()

    lr = LogisticRegression(max_iter=1000)
    rf = RandomForestClassifier()
    svm = SVC(probability=True)

    model = VotingClassifier(
        estimators=[('lr', lr), ('rf', rf), ('svm', svm)],
        voting='soft'
    )

    model.fit(X_train, y_train)

    joblib.dump(model, "models/model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")

    return model, X_test, y_test
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.metrics import recall_score, f1_score
from scipy.constants import precision
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score


def train():
    print("Loading data...")
    df = pd.read_csv("data/raw/creditcard.csv")

    X = df.drop(columns=["Class"])
    y = df["Class"]

    print("Splitting data ...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    mlflow.set_tracking_uri("http://localhost:5001")
    mlflow.set_experiment("Fraud_Detection_V1")

    with mlflow.start_run():
        print("Training...")
        params = {"n_estimators":10 , "max_depth": 5, "random_state": 42}
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)

        print("Evaluating model...")
        predictions = model.predict(X_test)

        precision = precision_score(y_test, predictions)
        recall = recall_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)

        print("Logging metrics...")
        mlflow.log_params(params)
        mlflow.log_metrics({"Precision": precision, "Recall": recall, "f1_score": f1})

        mlflow.sklearn.log_model(model, "random_forest_model")

if __name__ == "__main__":
    train()
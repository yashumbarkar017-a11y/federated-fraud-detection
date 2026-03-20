import pandas as pd
from sklearn.linear_model import LogisticRegression
import joblib

class SubBank:
    def __init__(self, name, data_path):
        self.name = name
        self.data_path = data_path
        self.model = LogisticRegression(max_iter=1000)

    def load_data(self):
        df = pd.read_csv(self.data_path)
        X = df.drop("isFraud", axis=1)
        y = df["isFraud"]
        return X, y

    def train(self):
        X, y = self.load_data()
        self.model.fit(X, y)
        print(f"{self.name} trained")

    def get_weights(self):
        return self.model.coef_, self.model.intercept_

    def set_weights(self, coef, intercept):
        self.model.coef_ = coef
        self.model.intercept_ = intercept

    def predict(self, X):
        return self.model.predict_proba(X)[:,1]

    def save_model(self):
        joblib.dump(self.model, f"{self.name}_model.pkl")
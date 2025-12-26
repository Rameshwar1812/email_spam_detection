import pandas as pd

from src.train import train_model
from src.predict import predict_email

DATA_PATH = "data/completeSpamAssassin.csv"


def load_data():
    data = pd.read_csv(DATA_PATH)

    print("Original columns:", list(data.columns))

    # Drop index column
    if "Unnamed: 0" in data.columns:
        data = data.drop(columns=["Unnamed: 0"])

    # Rename correctly
    data = data.rename(columns={
        "Body": "text",
        "Label": "label"
    })

    # Convert label: 1 → spam, 0 → ham
    data["label"] = data["label"].map({1: "spam", 0: "ham"})

    print("Final columns:", list(data.columns))
    print("Label distribution:")
    print(data["label"].value_counts())

    return data


def main():
    print("Loading dataset...")
    data = load_data()

    print("\nTraining spam detection pipeline...")
    model = train_model(data)

    print("\nTesting with a new email...")
    email = "Congratulations! You have won a free prize. Click now!"
    result = predict_email(model, email)

    print("Email:", email)
    print("Prediction:", result)


if __name__ == "__main__":
    main()

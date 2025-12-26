def predict_email(model, email_text: str):
    return model.predict([email_text])[0]

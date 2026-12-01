
import pandas as pd
import gradio as gr
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "disease_prediction_model.pkl")

train = pd.read_csv(BASE_DIR / "Training.csv")
train = train.loc[:, ~train.columns.str.contains("^Unnamed")]

symptoms = train.drop("prognosis", axis=1).columns.tolist()

def predict_disease(selected_symptoms):
    if not selected_symptoms:
        return "Please select at least one symptom."

    input_data = pd.DataFrame(
        [[1 if s in selected_symptoms else 0 for s in symptoms]],
        columns=symptoms
    )

    prediction = model.predict(input_data)
    return "Predicted Disease: " + prediction[0]

app = gr.Interface(
    fn=predict_disease,
    inputs=gr.CheckboxGroup(
        choices=symptoms,
        label="Select Your Symptoms"
    ),
    outputs=gr.Textbox(label="Prediction Result"),
    title="Disease Prediction System"
)

app.launch(share=False, inline=True)

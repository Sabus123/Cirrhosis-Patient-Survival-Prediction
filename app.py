import gradio as gr
import pandas as pd
import joblib
import traceback

# Load trained model
model = joblib.load("survival_ensemble_model.pkl")

FEATURE_COLUMNS = [
    "N_Days", "Drug", "Age", "Sex", "Ascites",
    "Hepatomegaly", "Spiders", "Edema",
    "Bilirubin", "Cholesterol", "Albumin", "Copper",
    "Alk_Phos", "SGOT", "Tryglicerides",
    "Platelets", "Prothrombin", "Stage"
]


def predict_survival(
    N_Days, Drug, Age, Sex, Ascites,
    Hepatomegaly, Spiders, Edema,
    Bilirubin, Cholesterol, Albumin, Copper,
    Alk_Phos, SGOT, Tryglicerides,
    Platelets, Prothrombin, Stage
):

    try:
        input_df = pd.DataFrame([[
    N_Days, Drug, Age, Sex, Ascites,
    Hepatomegaly, Spiders, Edema,
    Bilirubin, Cholesterol, Albumin, Copper,
    Alk_Phos, SGOT, Tryglicerides,
    Platelets, Prothrombin, Stage
]], columns=FEATURE_COLUMNS)


        prediction = model.predict(input_df)[0]

        return "High Risk of Death" if prediction == 1 else "Survival Likely"

    except Exception as e:
        return f"ERROR DETAILS:\n{traceback.format_exc()}"


app = gr.Interface(
    fn=predict_survival,
    inputs=[
        gr.Number(label="N_Days", value=400),
        gr.Dropdown(
            ["D-penicillamine", "Placebo"],
            label="Drug"
        ),
        gr.Number(label="Age", value=50),
        gr.Dropdown(["M", "F"], label="Sex"),
        gr.Dropdown(["Y", "N"], label="Ascites"),
        gr.Dropdown(["Y", "N"], label="Hepatomegaly"),
        gr.Dropdown(["Y", "N"], label="Spiders"),
        gr.Dropdown(["N", "S", "Y"], label="Edema"),
        gr.Number(label="Bilirubin", value=1.2),
        gr.Number(label="Cholesterol", value=200),
        gr.Number(label="Albumin", value=3.5),
        gr.Number(label="Copper", value=50),
        gr.Number(label="Alk_Phos", value=120),
        gr.Number(label="SGOT", value=40),
        gr.Number(label="Tryglicerides", value=120),
        gr.Number(label="Platelets", value=300),
        gr.Number(label="Prothrombin", value=12),
        gr.Number(label="Stage", value=3),
    ],

    outputs="text",
    title="Cirrhosis Patient Survival Prediction",
    description="Enter full clinical data to predict survival risk"
)

app.launch(share=True)

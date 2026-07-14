from flask import Flask, render_template, request
import numpy as np
import pickle
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

app = Flask(__name__)

# Load model
model = pickle.load(open("model.pkl","rb"))
le = pickle.load(open("label_encoder.pkl","rb"))

explainer = shap.TreeExplainer(model)

feature_names = [
"Nitrogen",
"Phosphorus",
"Potassium",
"Temperature",
"Humidity",
"pH",
"Rainfall"
]

# -------------------------------
# Language dictionary
# -------------------------------

translations = {

"en":{
"title":"AI Crop Recommendation System",
"recommended":"Recommended Crop",
"confidence":"Confidence",
"top_crops":"Top 3 Recommended Crops",
"feature_analysis":"Feature Contribution Analysis",
"explanation":"Why This Crop Was Recommended",
"retry":"Try Another Analysis"
},

"te":{
"title":"AI పంట సిఫార్సు వ్యవస్థ",
"recommended":"సిఫార్సు చేసిన పంట",
"confidence":"నమ్మకం",
"top_crops":"మూడు ఉత్తమ పంటలు",
"feature_analysis":"లక్షణాల ప్రభావ విశ్లేషణ",
"explanation":"ఈ పంటను ఎందుకు సూచించాం",
"retry":"మరొక విశ్లేషణ చేయండి"
}

}

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict",methods=["POST"])
def predict():

    language = request.form.get("language","en")
    text = translations[language]

    features = [
        float(request.form["N"]),
        float(request.form["P"]),
        float(request.form["K"]),
        float(request.form["temperature"]),
        float(request.form["humidity"]),
        float(request.form["ph"]),
        float(request.form["rainfall"])
    ]

    input_data = np.array([features])

    # Prediction
    prediction = model.predict(input_data)
    probabilities = model.predict_proba(input_data)

    crop = le.inverse_transform(prediction)[0]
    confidence = round(np.max(probabilities)*100,2)

    # ---------------------------
    # Top 3 crops
    # ---------------------------

    probs = probabilities[0]
    top3_index = probs.argsort()[-3:][::-1]
    top3_crops = le.inverse_transform(top3_index)
    top3_confidence = probs[top3_index]*100

    top3_results=[]

    for c,conf in zip(top3_crops,top3_confidence):

        top3_results.append({
        "crop":c,
        "confidence":round(conf,2)
        })

    # ---------------------------
    # SHAP explanation
    # ---------------------------

    shap_values = explainer(input_data)

    class_index = prediction[0]

    if len(shap_values.values.shape)==3:

        shap_values_for_class = shap_values.values[0,:,class_index]
        base_value = shap_values.base_values[0][class_index]

    else:

        shap_values_for_class = shap_values.values[0]
        base_value = shap_values.base_values[0]

    explanation = shap.Explanation(
        values=shap_values_for_class,
        base_values=base_value,
        data=input_data[0],
        feature_names=feature_names
    )

    plt.figure(figsize=(10,6))
    shap.plots.bar(explanation,show=False)

    graph_path="static/shap_plot.png"

    plt.tight_layout()
    plt.savefig(graph_path,bbox_inches="tight")
    plt.close()

    # ---------------------------
    # Text explanation
    # ---------------------------

    contributions = list(zip(feature_names,shap_values_for_class))

    contributions_sorted = sorted(
    contributions,
    key=lambda x: abs(x[1]),
    reverse=True
    )

    explanations=[]

    for feature,value in contributions_sorted[:4]:

        idx = feature_names.index(feature)
        actual_value=input_data[0][idx]

        if language=="te":

            if value>0:
                reason=f"{feature} విలువ ({actual_value}) {crop} పంట పెరుగుదలకు అనుకూలంగా ఉంది."
            else:
                reason=f"{feature} విలువ ({actual_value}) {crop} పంటకు కొంత ప్రతికూలంగా ఉంది."

        else:

            if value>0:
                reason=f"{feature} value ({actual_value}) positively supports the growth of {crop}."
            else:
                reason=f"{feature} value ({actual_value}) slightly reduces the suitability for {crop}."

        explanations.append(reason)


    if language=="te":

        main_explanation=f"ఈ వ్యవస్థ {crop} పంటను సూచిస్తుంది, ఎందుకంటే మట్టిలోని పోషకాలు మరియు వాతావరణ పరిస్థితులు ఈ పంట పెరుగుదలకు అనుకూలంగా ఉన్నాయి."

    else:

        main_explanation=f"The system recommends {crop} because the soil nutrients and environmental conditions match patterns learned from the dataset."

    return render_template(
    "result.html",
    crop=crop,
    confidence=confidence,
    graph=graph_path,
    explanation=main_explanation,
    reasons=explanations,
    top3_results=top3_results,
    text=text
    )


if __name__=="__main__":
    app.run(debug=True)
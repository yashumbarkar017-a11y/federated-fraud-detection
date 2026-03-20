import gradio as gr
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load model
model = joblib.load("BankA_model.pkl")
n_features = len(model.coef_[0])

# ==============================
# PREDICTION FUNCTION
# ==============================
def predict(amount, card, device, email):
    try:
        X = pd.DataFrame(np.zeros((1, n_features)))
        X.iloc[0, 0] = amount

        pred = model.predict(X)[0]
        prob = model.predict_proba(X)[0][1]

        # Result Card
        if pred == 1:
            result = f"""
            <div style='padding:25px;
                        background:rgba(255,0,0,0.12);
                        border-left:6px solid red;
                        border-radius:12px;
                        font-size:24px;
                        font-weight:600;
                        color:white;'>
                🚨 FRAUD DETECTED <br>
                Confidence: {prob:.2f}
            </div>
            """
            confidence = prob
        else:
            result = f"""
            <div style='padding:25px;
                        background:rgba(0,255,0,0.12);
                        border-left:6px solid green;
                        border-radius:12px;
                        font-size:24px;
                        font-weight:600;
                        color:white;'>
                ✅ LEGIT TRANSACTION <br>
                Confidence: {1-prob:.2f}
            </div>
            """
            confidence = 1 - prob

        # 📊 Graph (Dark Theme)
        fig, ax = plt.subplots()

        ax.bar(["Legit", "Fraud"], [1 - prob, prob])
        ax.set_ylim(0, 1)

        ax.set_facecolor("#111827")
        fig.patch.set_facecolor("#111827")

        ax.tick_params(colors='white')
        ax.set_title("Fraud Probability", color="white")

        for spine in ax.spines.values():
            spine.set_color("white")

        return result, confidence, fig

    except Exception as e:
        return f"<div style='color:red;'>Error: {str(e)}</div>", 0, None


# ==============================
# CSS (FINAL PROFESSIONAL STYLE)
# ==============================
css = """
body {
    background: linear-gradient(135deg, #020617, #0f172a);
    font-family: 'Segoe UI', sans-serif;
}

.gradio-container {
    max-width: 700px !important;
    margin: auto;
    padding-top: 20px;
}

h1 {
    text-align: center;
    color: white;
    font-size: 32px;
}

h3, h4 {
    text-align: center;
    color: #94a3b8;
}

.gr-box {
    background: rgba(255,255,255,0.05) !important;
    backdrop-filter: blur(10px);
    border-radius: 15px !important;
    border: 1px solid rgba(255,255,255,0.1);
}

.gr-button {
    border-radius: 10px !important;
    background: linear-gradient(90deg, #2563eb, #1d4ed8) !important;
    color: white !important;
    font-weight: 600;
    transition: 0.3s;
}

.gr-button:hover {
    transform: scale(1.08);
    background: linear-gradient(90deg, #1d4ed8, #1e40af) !important;
}
"""

# ==============================
# UI LAYOUT
# ==============================
with gr.Blocks(css=css) as demo:

    gr.Markdown("# 🏦 Federated Fraud Detection System")
    gr.Markdown("#### 🔐 Secure • Real-time • AI Powered")

    with gr.Group():
        amount = gr.Number(label="💰 Transaction Amount", value=1000)

        with gr.Row():
            card = gr.Dropdown(
                ["card1", "card2", "card3", "card4"],
                label="💳 Card Type"
            )
            device = gr.Dropdown(
                ["mobile", "desktop"],
                label="📱 Device Type"
            )
            email = gr.Dropdown(
                ["gmail.com", "yahoo.com", "outlook.com"],
                label="📧 Email Domain"
            )

    with gr.Row():
        submit_btn = gr.Button("🔍 Analyze Transaction")
        clear_btn = gr.Button("🔄 Reset")

    output = gr.HTML()
    confidence = gr.Slider(0, 1, label="Fraud Confidence", interactive=False)
    chart = gr.Plot()

    submit_btn.click(
        fn=predict,
        inputs=[amount, card, device, email],
        outputs=[output, confidence, chart],
        show_progress=True
    )

    clear_btn.click(
        fn=lambda: ("", 0, None),
        inputs=None,
        outputs=[output, confidence, chart]
    )

# ==============================
# RUN APP
# ==============================
demo.launch()
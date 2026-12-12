"""Gradio demo: compare how different policies decide to ask, answer, or hand over.

Run the training notebook first to produce clf.joblib, vec.joblib and Q.npy,
or point MODEL_DIR to where you saved them.
"""
import numpy as np
import joblib
import gradio as gr

MODEL_DIR = "."  # change if your saved files are elsewhere

clf = joblib.load(f"{MODEL_DIR}/clf.joblib")
vec = joblib.load(f"{MODEL_DIR}/vec.joblib")
Q = np.load(f"{MODEL_DIR}/Q.npy")

BANDS = [0.0, 0.3, 0.6, 0.85, 1.01]
N_BANDS = 4
BEST_THRESHOLD = 0.6  # replace with the threshold your sweep selected, if different
ACTIONS = ["Ask a clarifying question", "Answer directly", "Hand over to a human"]


def band_of(c):
    for i in range(N_BANDS):
        if BANDS[i] <= c < BANDS[i + 1]:
            return i
    return N_BANDS - 1


def classify(text):
    p = clf.predict_proba(vec.transform([text]))[0]
    return clf.classes_[p.argmax()], float(p.max())


def decide(message, asks_so_far=0):
    if not message.strip():
        return "Type a message first.", "", "", ""
    pred, conf = classify(message)
    b = band_of(conf)
    s = (b, min(asks_so_far, Q.shape[1] - 1))

    always_action = "Answer directly"
    threshold_action = "Ask a clarifying question" if conf < BEST_THRESHOLD else "Answer directly"
    qlearn_action = ACTIONS[int(Q[s].argmax())]

    summary = (
        f"Predicted intent: **{pred}**  \n"
        f"Classifier confidence: **{conf:.2f}** (band {b})"
    )
    return summary, always_action, threshold_action, qlearn_action


with gr.Blocks(title="Clarification Agent Demo") as demo:
    gr.Markdown(
        "# Customer Support Clarification Agent\n"
        "Type a short, vague customer message and see what three different policies "
        "would do: always answer, a fixed confidence threshold, and the Q-learning agent.\n\n"
        "_Built on the synthetic Bitext customer-support dataset — this is a research "
        "pilot, not a production assistant._"
    )
    msg = gr.Textbox(label="Customer message", placeholder="e.g. 'cancel' or 'my order'")
    asks = gr.Slider(0, 2, step=1, value=0, label="Clarifying questions already asked")
    btn = gr.Button("Decide")

    info = gr.Markdown()
    with gr.Row():
        always_out = gr.Textbox(label="Always answer")
        threshold_out = gr.Textbox(label="Fixed threshold")
        qlearn_out = gr.Textbox(label="Q-learning")

    btn.click(decide, inputs=[msg, asks], outputs=[info, always_out, threshold_out, qlearn_out])
    gr.Examples(
        examples=["cancel", "my order", "refund please", "login problem", "track package"],
        inputs=msg,
    )

if __name__ == "__main__":
    demo.launch()

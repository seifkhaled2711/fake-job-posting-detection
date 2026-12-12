"""
Fake Job Posting Detection: Gradio front end with a live mode (bonus).

Tab 1 "Classify": paste a job posting, choose a model, press the button.
Tab 2 "Live":     the result updates while you type (real-time client).

It loads the same models as the FastAPI backend (it reuses api/app.py), so
only one terminal is needed. Run from the project root:

    python frontend/app_gradio.py

then open http://127.0.0.1:7860
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # project root, to import api.app

import gradio as gr

from api.app import DEFAULT_MODEL, PredictRequest, available_models, predict

EXAMPLES = [
    ["Data Entry Clerk. We are a growing company. Work from home, no experience needed. Earn money fast. Apply using the link.", DEFAULT_MODEL],
    ["Senior Software Engineer. Our company builds cloud software for banks. Requirements: 5 years of experience with Python and SQL, "
     "a degree in computer science. Benefits: health insurance, pension and a learning budget.", DEFAULT_MODEL],
]


def classify(text: str, model: str):
    """Returns (verdict text, probabilities) for the Gradio outputs."""
    if not text or not text.strip():
        return "Type or paste a job posting.", {}
    try:
        r = predict(PredictRequest(text=text, model=model))
    except Exception as e:                                    # HTTPException (unknown model...) or validation error
        return f"Error: {getattr(e, 'detail', e)}", {}
    verdict = (f"**{r.label.upper()}**  \nfake probability {r.fake_probability:.1%} "
               f"(a posting is flagged when it is at least {r.threshold:.1%}); model: {r.model}")
    return verdict, {"fake": r.fake_probability, "real": 1 - r.fake_probability}


def build_ui() -> gr.Blocks:
    models = available_models()
    if not models:
        raise SystemExit("No model weights found in the models/ folder. Download at least DistilBERT.pt (see the README).")
    default = DEFAULT_MODEL if DEFAULT_MODEL in models else models[0]

    with gr.Blocks(title="Fake Job Posting Detection") as demo:
        gr.Markdown("# Fake Job Posting Detection\nPaste a job posting and see whether the model thinks it is real or fake.")
        with gr.Tabs():
            with gr.Tab("Classify"):
                model = gr.Dropdown(models, value=default, label="Model")
                text = gr.Textbox(lines=8, label="Job posting (title, company profile, description, requirements, benefits)")
                button = gr.Button("Classify", variant="primary")
                verdict = gr.Markdown()
                probs = gr.Label(label="Probabilities")
                button.click(classify, [text, model], [verdict, probs])
                gr.Examples(EXAMPLES, inputs=[text, model])

            with gr.Tab("Live"):
                gr.Markdown("The result updates while you type.")
                model_l = gr.Dropdown(models, value=default, label="Model")
                text_l = gr.Textbox(lines=8, label="Start typing a job posting")
                verdict_l = gr.Markdown()
                probs_l = gr.Label(label="Probabilities")
                text_l.input(classify, [text_l, model_l], [verdict_l, probs_l], trigger_mode="always_last", show_progress="hidden")
                model_l.change(classify, [text_l, model_l], [verdict_l, probs_l])
    return demo


if __name__ == "__main__":
    build_ui().launch()

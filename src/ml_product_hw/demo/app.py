import io
import json
import os

import gradio as gr
import requests
from PIL import Image

API_URL = os.environ.get("API_URL", "http://localhost:8081")
EXAMPLES_DIR = os.path.join(os.path.dirname(__file__), "examples")

CLASSES_PATH = os.environ.get("CLASSES_PATH", "serving_data/classes.json")

with open(CLASSES_PATH) as f:
    CLASSES = json.load(f)

DESCRIPTION = f"""
# Классификатор картинок CIFAR-10

Небольшая CNN, обученная на CIFAR-10. Модель видит картинку 32x32 пикселя
и знает только {len(CLASSES)} классов: {", ".join(CLASSES)}. Любую другую картинку
модель все равно отнесет к одному из этих классов, поэтому фото человека может
назвать лягушкой.
"""


def predict(image: Image.Image) -> tuple[dict[str, float], str, Image.Image]:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    try:
        response = requests.post(
            API_URL + "/predict",
            files={"file": ("image.png", buffer.getvalue(), "image/png")},
            timeout=10,
        )
    except requests.RequestException:
        raise gr.Error("Сервис модели недоступен") from None
    if response.status_code != 200:
        try:
            detail = response.json()["detail"]
        except ValueError:
            detail = response.text
        raise gr.Error(f"Сервис вернул ошибку: {detail}")

    result = response.json()
    label = dict(zip(result["classes"], result["probabilities"], strict=True))
    model = f"{result['model_name']}, версия {result['model_version']}"
    small = image.convert("RGB").resize((32, 32))
    return label, model, small


with gr.Blocks(title="CIFAR-10 демо") as demo:
    gr.Markdown(DESCRIPTION)
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="pil", label="Картинка")
        with gr.Column():
            label = gr.Label(num_top_classes=5, label="Топ-5 классов")
            model = gr.Textbox(label="Модель", interactive=False)
            small = gr.Image(label="Что видит модель (32x32)", interactive=False, height=128)
    gr.Examples(
        examples=[
            os.path.join(EXAMPLES_DIR, name + ".png")
            for name in ["cat", "dog", "ship", "airplane", "horse"]
        ],
        inputs=image,
        outputs=[label, model, small],
        fn=predict,
        run_on_click=True,
        cache_examples=False,
    )

    image.upload(predict, inputs=image, outputs=[label, model, small])


if __name__ == "__main__":
    demo.launch()

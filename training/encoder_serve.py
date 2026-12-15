"""Batch inference for the fine-tuned encoder, served as `encoder`. One warm L4 container.

    uv run modal deploy training/encoder_serve.py

The container stays up (no cold start between runs) and bills while it is up. Stop it with
`uv run modal app stop doc-router-encoder`. Called by eval/predictors.py (EncoderPredictor).
"""

import modal

from training.modal_env import CPU_CORES, DEFAULT_RUN, hf_secret, image, load_model, models_volume, volumes

app = modal.App("doc-router-encoder")


@app.cls(image=image, gpu="L4", cpu=CPU_CORES, volumes=volumes, secrets=[hf_secret],
         min_containers=1, scaledown_window=20 * 60, timeout=30 * 60)
class Encoder:
    @modal.enter()
    def start(self) -> None:
        self.loaded: dict = {}
        try:
            self.get(DEFAULT_RUN)
        except FileNotFoundError:
            print(f"no model for run '{DEFAULT_RUN}' yet; it loads on the first call that asks for it")

    def get(self, run: str):
        if run not in self.loaded:
            models_volume.reload()  # see models committed after this container started
            self.loaded[run] = load_model(run)
        return self.loaded[run]

    @modal.method()
    def predict(self, texts: list[str], batch_size: int = 32, run: str = DEFAULT_RUN) -> list[dict]:
        """One dict per text, in order: label, confidence (softmax), confidence_calibrated
        (temperature-scaled on the validation split), seconds (its batch's time), batch_len."""
        from training.common import softmax
        from training.modal_env import predict_logits

        model, tokenizer, meta = self.get(run)
        logits, seconds, sizes = predict_logits(model, tokenizer, texts, batch_size)
        raw, cal = softmax(logits), softmax(logits, meta["temperature"])
        labels = meta["labels"]
        return [dict(label=labels[int(p.argmax())], confidence=float(p.max()),
                     confidence_calibrated=float(c[p.argmax()]), seconds=s, batch_len=n)
                for p, c, s, n in zip(raw, cal, seconds, sizes, strict=True)]

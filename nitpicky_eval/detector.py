"""Average AI-detector score change. Corpus averages only: detectors are unreliable per text."""


def mean_shift(score, srcs, hyps):
    """score maps a list of texts to a list of AI probabilities."""
    src_scores, hyp_scores = score(srcs), score(hyps)
    mean_src, mean_hyp = sum(src_scores) / len(srcs), sum(hyp_scores) / len(hyps)
    return {"mean_source": mean_src, "mean_output": mean_hyp, "mean_change": mean_hyp - mean_src}


def detector_shift(srcs, hyps, model_id, ai_label):
    # Imported here because torch and transformers are an optional extra.
    from transformers import pipeline

    clf = pipeline("text-classification", model=model_id, top_k=None, truncation=True)

    def score(texts):
        return [{x["label"]: x["score"] for x in row}[ai_label] for row in clf(texts, batch_size=32)]

    return {"model": model_id, "ai_label": ai_label, **mean_shift(score, srcs, hyps)}

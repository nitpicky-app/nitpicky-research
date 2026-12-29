"""A GECToR tagger whose edits land on the writer's original text, so untouched text stays exactly as typed.

The port rebuilds each sentence from its tokens ("dragon-slayer" came back as "dragon - slayer"). Here the text is split into words with
their positions, the model's tags are applied over several passes, and only the words that changed become edits on the original string.
Per-tag thresholds let style-prone tags such as optional commas need more confidence than real error tags.
"""
import re
from difflib import SequenceMatcher

NO_SPACE_BEFORE = re.compile(r"^(?:[.,!?;:%)\]}]|'s|'re|'ve|'ll|'d|'m|n't)$", re.I)
NO_SPACE_AFTER = re.compile(r"^[(\[{$]$")


def join(tokens):
    """Tokens back into text, attaching punctuation and contractions the way people type them."""
    out = ""
    for t in tokens:
        if out and not NO_SPACE_BEFORE.match(t) and not NO_SPACE_AFTER.match(out.split(" ")[-1]):
            out += " "
        out += t
    return out


def apply_labels(tokens, labels, transform):
    """One pass of tags over (text, origin) tokens. Origins are only for debugging; edits come from a diff at the end."""
    out = []
    skip = False
    for k, (text, origin) in enumerate(tokens):
        if skip:
            skip = False
            continue
        label = labels[k] if k < len(labels) else "$KEEP"
        if label in ("$KEEP", "<PAD>", "<OOV>") or text == "$START" and not label.startswith("$APPEND_"):
            out.append((text, origin))
        elif label.startswith("$APPEND_"):
            out += [(text, origin), (label[len("$APPEND_"):], None)]
        elif label.startswith("$REPLACE_"):
            out.append((label[len("$REPLACE_"):], origin))
        elif label == "$DELETE":
            continue
        elif label.startswith("$TRANSFORM_"):
            out.append((transform(text, label) or text, origin))
        elif label in ("$SPELL", "$SPLIT"):  # added labels (G8): the model finds the word, a dictionary supplies the fix
            try:
                from nitpicky_model.spell import fix
            except ImportError:  # on a GPU machine spell.py sits next to this file
                from spell import fix
            right = fix(text, label)
            out += [(text, origin)] if not right else [(w, origin if n == 0 else None) for n, w in enumerate(right.split(" "))]
        elif label in ("$MERGE_SPACE", "$MERGE_HYPHEN") and k + 1 < len(tokens):
            out.append((text + ("-" if label == "$MERGE_HYPHEN" else "") + tokens[k + 1][0], origin))
            skip = True
        else:
            out.append((text, origin))
    return out


def edits_between(source, words, final):
    """Span edits on `source` that turn its words into `final`. `words` are (text, start, end) with positions in source."""
    a, b = [w[0] for w in words], final
    edits = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        new = join(b[j1:j2])
        if i1 == i2 and b[j1:j2] == ["-"] and 0 < i1 < len(a):  # a compound's hyphen replaces the space: "long term" -> "long-term"
            edits.append({"start": words[i1 - 1][2], "end": words[i1][1], "replacement": "-"})
            continue
        if i1 < i2:
            start, end = words[i1][1], words[i2 - 1][2]
            # A replacement that opens with attached punctuation ("we" -> ". We" when a run-on is split) takes the space before it,
            # so the text reads "idea. We", not "idea . We".
            if new and NO_SPACE_BEFORE.match(b[j1]) and start > 0 and source[start - 1] == " ":
                start -= 1
            # One that starts on an attached token ("'s", "n't", a comma) and opens with a spaced word keeps the space: "children's are" ->
            # "children were", not "childrenwere".
            elif new and NO_SPACE_BEFORE.match(a[i1]) and not NO_SPACE_BEFORE.match(b[j1]) and start > 0 and source[start - 1] != " ":
                new = " " + new
        else:  # an insertion: attach it to the end of the word before, or the start of the text
            start = end = words[i1 - 1][2] if i1 > 0 else (words[0][1] if words else 0)
            # A plural possessive's apostrophe joins its word ("students" -> "students'"), not "students '".
            if i1 > 0 and new and not NO_SPACE_BEFORE.match(b[j1]) and not (b[j1] == "'" and a[i1 - 1][-1:] in ("s", "S")):
                new = " " + new
            elif i1 == 0 and new:
                new = new + " "
        if i1 < i2 and not new:  # a deletion: also take the space before it, so no double space is left
            if start > 0 and source[start - 1] == " ":
                start -= 1
            # The space after goes only at the very start: deleting an attached comma ("remember, that") must keep the space after
            # it, or the words run together ("rememberthat" in 5 of 100 BEA dev false alarms).
            elif start == 0 and end < len(source) and source[end:end + 1] == " ":
                end += 1
        edits.append({"start": start, "end": end, "replacement": new})
    return edits


class Tagger:
    def __init__(self, path, verbs, max_length=80, device="cpu", nlp=None, onnx=None, padding="longest"):
        """onnx: an exported model file to run with ONNX Runtime instead of PyTorch (path still supplies the config and tokenizer).
        padding: "longest" (default) pads a batch only to its longest sentence, about twice as fast and identical on 2,000 cweb-tune
        sentences; "max_length" pads every sentence to 80 tokens, as the port does."""
        import importlib

        import gector.modeling
        import torch
        from gector.modeling import GECToR
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        # Its constructor fetches the base encoder's weights, which transformers 5 refuses inside from_pretrained. The checkpoint holds them all.
        if onnx:
            import onnxruntime
            from gector.configuration import GECToRConfig

            self.config = GECToRConfig.from_pretrained(path)
            options = onnxruntime.SessionOptions()
            self.session = onnxruntime.InferenceSession(str(onnx), options, providers=["CPUExecutionProvider"])
        else:
            load = gector.modeling.AutoModel.from_pretrained
            gector.modeling.AutoModel.from_pretrained = lambda name, **kw: AutoModel.from_config(AutoConfig.from_pretrained(name), **kw)
            try:
                self.model = GECToR.from_pretrained(path).eval().to(device)
            finally:
                gector.modeling.AutoModel.from_pretrained = load
            self.config, self.session = self.model.config, None
        self.device, self.padding = device, padding
        if getattr(self.config, "max_length", None) is None:
            self.config.max_length = max_length
        self.tok = AutoTokenizer.from_pretrained(path)
        run = importlib.import_module("gector.predict")  # the package exports a function under the module's name
        self.encode, self.decode = run.load_verb_dict(verbs)
        self.transform = lambda token, label: run.g_transform_processer(token, label, self.encode, self.decode)
        self.torch = torch
        if nlp is None:  # the same spaCy pipeline the scoring uses; a GPU machine passes its own
            from nitpicky_eval.grammar import annotator
            nlp = annotator().nlp
        self.nlp = nlp
        from collections import Counter
        self.fired = Counter()  # how often each label is applied, for finding style-prone ones
        self.cache = None  # set to {} to reuse model scores across calls, e.g. a threshold sweep

    def words(self, text):
        return [(t.text, t.idx, t.idx + len(t.text)) for t in self.nlp.tokenizer(text) if not t.is_space]

    def logits(self, input_ids, attention_mask):
        """Label and detection scores, from PyTorch or the exported model."""
        if self.session is not None:
            labels, detected, *_ = self.session.run(None, {"input_ids": input_ids.numpy(), "attention_mask": attention_mask.numpy()})  # a --hidden export has a third output
            return self.torch.from_numpy(labels), self.torch.from_numpy(detected)
        out = self.model.forward(input_ids.to(self.device), attention_mask.to(self.device))
        return out.logits_labels, out.logits_d

    def detection(self, text):
        """[(start, end, probability the word is an error)] for each word of text, from the detection head (one model pass)."""
        ws = self.words(text)
        cfg = self.config
        enc = self.tok([["$START"] + [w[0] for w in ws]], return_tensors="pt", max_length=cfg.max_length, truncation=True,
                       is_split_into_words=True, add_special_tokens=not cfg.is_official_model)
        with self.torch.no_grad():
            _, detected = self.logits(enc["input_ids"], enc["attention_mask"])
        p = self.torch.softmax(detected, dim=-1)[0, :, cfg.d_label2id[cfg.incorrect_label]]
        ids, out = enc.word_ids(0), {}
        for j, w in enumerate(ids):
            if w is not None and w > 0 and w - 1 not in out:
                out[w - 1] = float(p[j])
        return [(s, e, out.get(k, 0.0)) for k, (_, s, e) in enumerate(ws)]

    def scores(self, batch_tokens):
        """What the model says about each token list, before any threshold: per word, the $KEEP probability and the best other
        label with its probability; per sentence, the highest error probability. With self.cache set (a dict), each token list
        is only run once, so a sweep over thresholds reruns the model only for sentences it hasn't seen in that state."""
        torch, cfg = self.torch, self.config
        cache = self.cache if self.cache is not None else {}
        todo = [tokens for tokens in dict.fromkeys(map(tuple, batch_tokens)) if tokens not in cache]
        if todo:
            enc = self.tok([list(t) for t in todo], return_tensors="pt", max_length=cfg.max_length, padding=self.padding, truncation=True,
                           is_split_into_words=True, add_special_tokens=not cfg.is_official_model)
            with torch.no_grad():
                labels, detected = self.logits(enc["input_ids"], enc["attention_mask"])
                probs = torch.softmax(labels, dim=-1).cpu()
                detect = torch.softmax(detected, dim=-1)[:, :, cfg.d_label2id[cfg.incorrect_label]].cpu()
            keep = cfg.label2id[cfg.keep_label]
            p_keep = probs[:, :, keep].clone()
            probs[:, :, keep] = -1.0
            p_other, other = probs.max(dim=-1)
            for i, tokens in enumerate(todo):
                ids = enc.word_ids(i)
                first = [j for j, w in enumerate(ids) if w is not None and (j == 0 or ids[j - 1] != w)]
                sentence_error = float(detect[i, first].max()) if first else 0.0
                cache[tokens] = (sentence_error, [(float(p_keep[i, j]), int(other[i, j]), float(p_other[i, j])) for j in first])
        return [cache[tuple(tokens)] for tokens in batch_tokens]

    def tag(self, batch_tokens, keep_confidence, min_error_prob, label_min):
        """Word-level tags for each token list, with the port's two dials plus a per-label minimum probability.
        As in the port: keep_confidence is added to $KEEP's probability before the best label is picked."""
        cfg = self.config
        result = []
        for sentence_error, words in self.scores(batch_tokens):
            labels = []
            for p_keep, other, p_other in words:
                label = cfg.id2label[other] if p_other > p_keep + keep_confidence else "$KEEP"
                chosen = label if label != "$KEEP" and sentence_error >= min_error_prob and p_other >= max(min_error_prob, label_min(label)) else "$KEEP"
                if chosen != "$KEEP":
                    self.fired[chosen] += 1
                labels.append(chosen)
            result.append(labels)
        return result

    def correct(self, texts, keep_confidence=0.0, min_error_prob=0.6, label_min=lambda label: 0.0, iterations=5, batch_size=32):
        """Edits on each original text."""
        all_words = [self.words(t) for t in texts]
        states = [[("$START", None)] + [(w[0], k) for k, w in enumerate(ws)] for ws in all_words]
        active = list(range(len(states)))
        for _ in range(iterations):
            # Only sentences that changed in the last pass get tagged again, as in the original.
            still = []
            for s in range(0, len(active), batch_size):
                chunk = active[s:s + batch_size]
                tags = self.tag([[t for t, _ in states[k]] for k in chunk], keep_confidence, min_error_prob, label_min)
                for k, labels in zip(chunk, tags):
                    new = apply_labels(states[k], labels, self.transform)
                    if [t for t, _ in new] != [t for t, _ in states[k]]:
                        still.append(k)
                    states[k] = new
            active = still
            if not active:
                break
        return [edits_between(text, ws, [t for t, _ in st if t != "$START"]) for text, ws, st in zip(texts, all_words, states)]

"""The DPO pieces for the 12B's preference round, kept apart from remote_llm.py so they're tested on the test machine (CPU, a
tiny random model) before any GPU time. Copied next to remote_llm.py on the GPU machine.

DPO (Rafailov et al. 2023): loss = -log sigmoid(beta * ((log pi(chosen) - log ref(chosen)) - (log pi(rejected) - log ref(rejected)))),
log-probabilities summed over the answer's tokens only. The policy starts from the SFT adapter (the probe); the reference is a frozen
copy of the same adapter.

S5 adds EPO (Liang et al., COLING 2025): each answer token's log-probability is weighted (where chosen and rejected part: the
first token of each differing stretch weighs `pivot`, the rest of it `edit`; everything else 1), a margin `gap` is subtracted inside
the sigmoid, and (RPO, Pang et al. 2024) `nll` x chosen's mean token NLL is added. pivot = edit = 1, gap = nll = 0 is L12's plain DPO.

uv run --no-sync python -m training.dpo_core     (self-check)
"""
import torch
import torch.nn.functional as F


def token_logprobs(logits, labels):
    """log p(token) at the answer positions (labels != -100), 0 elsewhere, [B, T - 1]: position t predicts labels[t] from logits[t - 1]."""
    logits, labels = logits[:, :-1].float(), labels[:, 1:]
    picked = torch.gather(F.log_softmax(logits, dim=-1), 2, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return picked * (labels != -100)


def answer_logprob(logits, labels, weights=None):
    """Sum of log p(token) over the answer, per row; weights [B, T] (aligned with labels) make it EPO's weighted sum."""
    picked = token_logprobs(logits, labels)
    return (picked * weights[:, 1:]).sum(-1) if weights is not None else picked.sum(-1)


def epo_weights(chosen, rejected, pivot, edit):
    """S5: per-token weights for two answers (token ids). Where they differ (difflib opcodes), the first token of each stretch on each
    side is the pivot and the rest of the stretch weighs `edit`; when a stretch is empty on one side (the other side inserted tokens),
    that side's token at the point they part (the next one, or the end token) is the pivot. Everything else weighs 1."""
    from difflib import SequenceMatcher
    wc, wr = [1.0] * len(chosen), [1.0] * len(rejected)
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, chosen, rejected, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        for w, a, b in ((wc, i1, i2), (wr, j1, j2)):
            if a < b:
                w[a] = max(w[a], pivot)
                for k in range(a + 1, b):
                    w[k] = max(w[k], edit)
            elif a < len(w):
                w[a] = max(w[a], pivot)
    return wc, wr


def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta=0.1, gap=0.0):
    """Mean DPO loss (EPO: minus the margin `gap` inside the sigmoid) and the share of pairs where the policy already prefers chosen by
    more than the reference does."""
    margin = beta * ((pi_chosen - ref_chosen) - (pi_rejected - ref_rejected))
    return -F.logsigmoid(margin - gap).mean(), (margin > 0).float().mean()


def simpo_loss(avg_chosen, avg_rejected, beta=2.0, gamma=1.0):
    """RV15, SimPO (Meng et al. 2024): reference-free, on the length-normalised (mean per answer token) log-probabilities, with a
    target margin gamma: -log sigmoid(beta * (avg chosen - avg rejected) - gamma). Also the share of pairs past the margin."""
    margin = beta * (avg_chosen - avg_rejected) - gamma
    return -F.logsigmoid(margin).mean(), (margin > 0).float().mean()


def pair_batch(tok, encode, pairs, pivot=1.0, edit=1.0):
    """Rows chosen then rejected: (ids, labels, mask, weights) padded on the right, for one forward pass. encode(tok, {input, target,
    ...}). weights: 1 on every answer token, or EPO's (epo_weights) when pivot or edit isn't 1; 0 on the prompt and the padding."""
    rows = [encode(tok, {**p, "target": p["chosen"]}) for p in pairs] + [encode(tok, {**p, "target": p["rejected"]}) for p in pairs]
    answers = [[t for t in l if t != -100] for _, l in rows]
    ws = [[1.0] * len(a) for a in answers]
    if pivot != 1.0 or edit != 1.0:
        k = len(pairs)
        for n in range(k):
            ws[n], ws[k + n] = epo_weights(answers[n], answers[k + n], pivot, edit)
    width = max(len(i) for i, _ in rows)
    ids = torch.tensor([i + [tok.pad_token_id] * (width - len(i)) for i, _ in rows])
    labels = torch.tensor([l + [-100] * (width - len(l)) for _, l in rows])
    mask = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i, _ in rows])
    weights = torch.tensor([[0.0] * (len(i) - len(w)) + w + [0.0] * (width - len(i)) for (i, _), w in zip(rows, ws)])
    return ids, labels, mask, weights


def train(model, params, tok, encode, pairs, beta=0.1, lr=5e-6, pairs_per_batch=4, accum=2, warmup=10, device="cuda", log=print,
          pivot=1.0, edit=1.0, gap=0.0, nll=0.0, simpo_gamma=None, scaler=None):
    """One epoch of DPO over `pairs` ({input, chosen, rejected}). The reference is the model as it starts (the SFT adapter), so its
    log-probabilities are computed once, before any update. S5 (EPO + RPO): the pivot/edit token weights, the margin `gap`, and `nll`
    x chosen's mean token NLL added to the loss; the defaults are L12's plain DPO. warmup=None: a tenth of the steps (EPO's ratio).
    Returns {first, last: mean loss of the first/last tenth, acc: share of pairs in the last tenth where chosen beats rejected by
    more than the reference's margin}. scaler: a torch.amp.GradScaler for fp16 compute on a T4 (no bf16); None = as before."""
    batches = [pairs[k:k + pairs_per_batch] for k in range(0, len(pairs), pairs_per_batch)]
    model.eval()
    ref = []
    with torch.no_grad():
        for chunk in batches if simpo_gamma is None else ():  # RV15 SimPO (simpo_gamma set): reference-free, beta is SimPO's
            ids, labels, mask, w = (x.to(device) for x in pair_batch(tok, encode, chunk, pivot, edit))
            ref.append(answer_logprob(model(input_ids=ids, attention_mask=mask).logits, labels, w).cpu())
    steps = max(1, len(batches) // accum)
    warmup = warmup or max(1, steps // 10)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, (steps - s) / steps))
    model.train()
    losses, accs = [], []
    for n, (chunk, r) in enumerate(zip(batches, ref if simpo_gamma is None else [None] * len(batches)), 1):
        ids, labels, mask, w = (x.to(device) for x in pair_batch(tok, encode, chunk, pivot, edit))
        picked = token_logprobs(model(input_ids=ids, attention_mask=mask).logits, labels)
        lp = (picked * w[:, 1:]).sum(-1)
        k = len(chunk)
        if simpo_gamma is None:
            loss, acc = dpo_loss(lp[:k], lp[k:], r[:k].to(lp.device), r[k:].to(lp.device), beta, gap)
        else:
            avg = lp / (labels[:, 1:] != -100).sum(-1).clamp(min=1)
            loss, acc = simpo_loss(avg[:k], avg[k:], beta, simpo_gamma)
        if nll:  # RPO: chosen's mean token NLL, unweighted
            loss = loss - nll * picked[:k].sum() / (labels[:k, 1:] != -100).sum()
        (scaler.scale(loss / accum) if scaler else loss / accum).backward()
        losses.append(loss.item()), accs.append(acc.item())
        if n % accum == 0 or n == len(batches):
            if scaler:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt) if scaler else opt.step()
            scaler.update() if scaler else None
            sched.step(), opt.zero_grad(set_to_none=True)
        if n % 50 == 0:
            log(f"dpo batch {n}/{len(batches)} loss={sum(losses[-50:]) / len(losses[-50:]):.4f} acc={sum(accs[-50:]) / len(accs[-50:]):.2f}")
    tenth = max(1, len(losses) // 10)
    return {"first": sum(losses[:tenth]) / tenth, "last": sum(losses[-tenth:]) / tenth, "acc": sum(accs[-tenth:]) / tenth}


def kto_loss(pi, ref, desirable, beta=0.1, z0=0.0, w_d=1.0, w_u=1.0):
    """RV23, KTO (Ethayarajh et al. 2024) on unpaired labels: r = log pi(y|x) - log ref(y|x) (summed over the answer); desirable rows
    lose 1 - sigmoid(beta (r - z0)), undesirable ones 1 - sigmoid(beta (z0 - r)), weighted w_d / w_u. Returns the mean loss."""
    r = pi - ref
    loss = torch.where(desirable, w_d * (1 - torch.sigmoid(beta * (r - z0))), w_u * (1 - torch.sigmoid(beta * (z0 - r))))
    return loss.mean()


def row_batch(tok, encode, rows):
    """(ids, labels, mask) padded on the right for rows {input, target, ...}."""
    enc = [encode(tok, r) for r in rows]
    width = max(len(i) for i, _ in enc)
    ids = torch.tensor([i + [tok.pad_token_id] * (width - len(i)) for i, _ in enc])
    labels = torch.tensor([l + [-100] * (width - len(l)) for _, l in enc])
    mask = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i, _ in enc])
    return ids, labels, mask


def train_kto(model, params, tok, encode, rows, beta=0.1, lr=1e-5, batch=8, w_d=1.0, w_u=1.0, device="cuda", log=print):
    """One epoch of KTO over rows {input, target, desirable, ...}; the reference is the model as it starts (log-probabilities
    computed once). z0 = the batch's mean r, clamped at 0 and detached.
    ponytail: z0 from the same batch's rows, not KTO's mismatched (x, y') pairs; upgrade if the estimate looks biased."""
    chunks = [rows[k:k + batch] for k in range(0, len(rows), batch)]
    model.eval()
    with torch.no_grad():
        ref = [answer_logprob(model(input_ids=i.to(device), attention_mask=m.to(device)).logits, l.to(device)).cpu()
               for i, l, m in (row_batch(tok, encode, c) for c in chunks)]
    steps = len(chunks)
    warm = max(1, steps // 10)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / steps))
    model.train()
    losses = []
    for n, (c, r) in enumerate(zip(chunks, ref), 1):
        ids, labels, mask = (x.to(device) for x in row_batch(tok, encode, c))
        pi = answer_logprob(model(input_ids=ids, attention_mask=mask).logits, labels)
        r = r.to(pi.device)
        z0 = (pi - r).mean().clamp(min=0).detach()
        good = torch.tensor([bool(x["desirable"]) for x in c], device=pi.device)
        loss = kto_loss(pi, r, good, beta, z0, w_d, w_u)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if n % 50 == 0:
            log(f"kto batch {n}/{steps} loss={sum(losses[-50:]) / len(losses[-50:]):.4f}")
    tenth = max(1, len(losses) // 10)
    return {"first": sum(losses[:tenth]) / tenth, "last": sum(losses[-tenth:]) / tenth}


def smoke():
    """The whole loop on the test machine's CPU: a tiny random Llama-style model, a real tokenizer, 24 pairs, a high learning rate: the loss
    must fall and chosen must come to beat rejected."""
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
    from run_state import prompt
    tok = AutoTokenizer.from_pretrained("data/models/b2/onnx-community/Qwen3-1.7B-ONNX")
    tok.pad_token = tok.pad_token or tok.eos_token
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=256))

    def encode(tok, row):
        asked = tok(prompt(row["input"])).input_ids
        answer = tok(" " + row["target"], add_special_tokens=False).input_ids + [tok.eos_token_id]
        return asked + answer, [-100] * len(asked) + answer
    pairs = [{"input": f"She go home {k}.", "chosen": f"She goes home {k}.", "rejected": f"She elegantly proceeds homeward {k}."} for k in range(24)]
    stats = train(model, [p for p in model.parameters()], tok, encode, pairs * 4, lr=3e-3, warmup=1, device="cpu", log=lambda s: None)
    assert stats["last"] < stats["first"] and stats["acc"] > 0.5, stats
    # S5: the same pairs through EPO + RPO (S5's settings): weights line up with the answer, the loss falls, chosen wins
    ids, labels, mask, w = pair_batch(tok, encode, pairs[:2], 8.0, 4.0)
    assert ((w > 0) == (labels != -100)).all() and (w == 8.0).any() and (w == 4.0).any()
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=256))
    epo = train(model, [p for p in model.parameters()], tok, encode, pairs * 4, beta=0.5, lr=3e-3, warmup=None, device="cpu",
                log=lambda s: None, pivot=8.0, edit=4.0, gap=1.0, nll=1.0)
    assert epo["last"] < epo["first"] and epo["acc"] > 0.5, epo
    # RV15: SimPO + NLL (CPO-SimPO), reference-free: the loss falls and chosen comes to beat rejected past the margin
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=256))
    sim = train(model, [p for p in model.parameters()], tok, encode, pairs * 4, beta=2.0, lr=3e-3, warmup=1, device="cpu",
                log=lambda s: None, nll=1.0, simpo_gamma=0.5)
    assert sim["last"] < sim["first"] and sim["acc"] > 0.5, sim
    # RV23: KTO on the same pairs as unpaired labels: the loss falls and chosen ends up more likely than rejected
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=256))
    rows = [r for p in pairs for r in ({"input": p["input"], "target": p["chosen"], "desirable": True},
                                       {"input": p["input"], "target": p["rejected"], "desirable": False})]
    kto = train_kto(model, [p for p in model.parameters()], tok, encode, rows * 4, beta=1.0, lr=3e-3, device="cpu", log=lambda s: None)
    ids, labels, mask = pair_batch(tok, encode, pairs[:4])[:3]
    with torch.no_grad():
        lp = answer_logprob(model(input_ids=ids, attention_mask=mask).logits, labels)
    assert kto["last"] < kto["first"] and (lp[:4] > lp[4:]).all(), (kto, lp)
    print("dpo_core smoke:", {k: round(v, 3) for k, v in stats.items()}, "EPO:", {k: round(v, 3) for k, v in epo.items()}, "ALL CHECKS PASSED")


def test():
    # answer_logprob: a model that puts all mass on the right token scores 0; only answer positions count
    labels = torch.tensor([[-100, -100, 2, 1]])
    logits = torch.full((1, 4, 3), -1e4)
    logits[0, 1, 2] = 0
    logits[0, 2, 1] = 0
    assert abs(answer_logprob(logits, labels).item()) < 1e-3
    logits[0, 2, 1], logits[0, 2, 0] = -1e4, 0  # now the second answer token is impossible
    assert answer_logprob(logits, labels).item() < -1e3
    # dpo_loss: equal to the reference -> log 2; preferring chosen -> lower; preferring rejected -> higher
    z = torch.zeros(4)
    loss, acc = dpo_loss(z, z, z, z)
    assert abs(loss.item() - torch.log(torch.tensor(2.0)).item()) < 1e-6 and acc.item() == 0
    better, acc = dpo_loss(torch.ones(4), z, z, z)
    worse, _ = dpo_loss(z, torch.ones(4), z, z)
    assert better.item() < loss.item() < worse.item() and acc.item() == 1
    # the margin: equal to the reference with gap 1 -> -log sigmoid(-1)
    assert abs(dpo_loss(z, z, z, z, gap=1.0)[0].item() - (-F.logsigmoid(torch.tensor(-1.0))).item()) < 1e-6
    # weights: answer_logprob sums w x log p over the answer
    logits[0, 2, 1], logits[0, 2, 0] = 0, -1e4
    logits[0, 1, 2], logits[0, 1, 0] = -1.0, 0.0  # first answer token now has log p < 0
    lp1 = answer_logprob(logits, labels).item()
    assert abs(answer_logprob(logits, labels, torch.tensor([[0.0, 0.0, 3.0, 1.0]])).item() - 3 * lp1) < 1e-3
    # epo_weights: a replacement (pivot then edit), an insertion on one side (the other side's next token is its pivot), the end
    c, r = [1, 2, 3, 4, 9], [1, 7, 8, 8, 4, 9]
    assert epo_weights(c, r, 8, 4) == ([1, 8, 4, 1, 1], [1, 8, 4, 4, 1, 1])
    assert epo_weights([1, 2, 9], [1, 2, 5, 9], 8, 4) == ([1, 1, 8], [1, 1, 8, 1])  # rejected inserts 5: chosen's pivot is its end token
    assert epo_weights([1, 2, 5], [1, 2], 8, 4) == ([1, 1, 8], [1, 1])  # chosen's extra token at the very end: rejected has no token there
    assert epo_weights([1, 2], [1, 2], 8, 4) == ([1, 1], [1, 1])
    # simpo_loss: equal averages with no margin -> log 2; chosen ahead -> lower; the margin raises it
    assert abs(simpo_loss(z, z, 2.0, 0.0)[0].item() - torch.log(torch.tensor(2.0)).item()) < 1e-6
    assert simpo_loss(torch.ones(4), z, 2.0, 0.0)[0].item() < simpo_loss(z, z, 2.0, 0.0)[0].item() < simpo_loss(z, z, 2.0, 1.0)[0].item()
    assert simpo_loss(torch.ones(4), z, 2.0, 1.0)[1].item() == 1 and simpo_loss(torch.ones(4), z, 2.0, 3.0)[1].item() == 0
    # kto_loss: at r = z0 every row loses 0.5; a desirable row with higher r loses less, an undesirable one more
    t, f = torch.tensor([True]), torch.tensor([False])
    assert abs(kto_loss(z[:1], z[:1], t).item() - 0.5) < 1e-6 and abs(kto_loss(z[:1], z[:1], f).item() - 0.5) < 1e-6
    one = torch.ones(1)
    assert kto_loss(one, z[:1], t).item() < 0.5 < kto_loss(one, z[:1], f).item()
    assert abs(kto_loss(z[:1], z[:1], f, w_u=0.6).item() - 0.3) < 1e-6
    print("dpo_core: ALL CHECKS PASSED")


if __name__ == "__main__":
    test()
    import sys
    sys.path.insert(0, "training")
    smoke()

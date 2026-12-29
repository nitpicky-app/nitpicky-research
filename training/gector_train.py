# gotutiyan's GECToR train.py (MIT License, Copyright (c) 2022 gotutiyan, https://github.com/gotutiyan/gector), with two changes:
# every epoch is saved to its own folder, so a checkpoint can be picked by F0.5 on held-out W&I, not tag accuracy; and the base
# encoder is built from its config, since transformers 5 refuses to load its weights inside from_pretrained (the checkpoint has them all).
# Also --add_labels: new labels such as $SPELL and $SPLIT on a restored model, starting from <OOV>'s weights.
import argparse
import gector.modeling
from transformers import AutoConfig, AutoModel
_PLAIN = gector.modeling.AutoModel.from_pretrained


def restore(path):
    """A saved GECToR with its weights. Its encoder is built from config inside, since transformers 5 refuses to load weights there (the
    checkpoint has them all). Only here: a plain start (GECToR(config=...)) must load the published encoder weights (
    a global patch would start a plain encoder from random weights)."""
    gector.modeling.AutoModel.from_pretrained = lambda name, **kw: AutoModel.from_config(AutoConfig.from_pretrained(name), **kw)
    try:
        return GECToR.from_pretrained(path)
    finally:
        gector.modeling.AutoModel.from_pretrained = _PLAIN


def train_command(job):
    """The accelerate command remote_gector runs for one job of jobs.json. A job with "start": "plain" starts from a plain encoder ("base" is
    its Hugging Face id) with a label vocabulary built from its own training file; "cold_epochs" trains only the new layers first."""
    cmd = ["accelerate", "launch", "--num_processes", "1", "--mixed_precision", "no", "gector_train.py",
           "--train_file", job["train"], "--valid_file", job.get("valid", "wi.dev.tagged"), "--save_dir", job["name"],
           "--n_epochs", str(job.get("epochs", 3)), "--n_cold_epochs", str(job.get("cold_epochs", 0)), "--batch_size", str(job.get("batch", 32)),
           "--accumulation", str(job.get("accumulation", 4)), "--lr", str(job.get("lr", "1e-5")), "--lr_scheduler_type", "constant", "--max_len", str(job.get("max_len", 80)),
           "--seed", str(job.get("seed", 10))]
    if job.get("start") == "plain":
        cmd += ["--model_id", job["base"]] + (["--n_max_labels", "5000"] if job.get("labels") == "build" else [])
    else:
        cmd += ["--restore_dir", job["base"]]
    cmd += ["--save_rows", ",".join(map(str, job["save_rows"]))] if job.get("save_rows") else []  # The data curve
    cmd += ["--stop_rows", str(job["stop_rows"])] if job.get("stop_rows") else []
    return cmd + (["--add_labels", job["add_labels"]] if job.get("add_labels") else [])


def crossed(before, after, marks):
    """The marks (rows seen) passed between two counts: a checkpoint is saved at each."""
    return [m for m in marks if before < m <= after]


def select_sets(job, have):
    """The scoring sets an epoch is chosen on: the job's "select" list, else cweb-tune and GMEG-wiki dev as before."""
    return [n for n in job["select"] if n in have] if job.get("select") else [n for n in ("cweb-tune", "gmeg-wiki-dev") if n in have]
from transformers import AutoTokenizer, get_scheduler
from gector import (
    GECToR,
    GECToRConfig,
    load_dataset,
    build_vocab,
    load_vocab_from_config,
    load_vocab_from_official
)
import torch
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel
import os
from tqdm import tqdm
import json
from accelerate import Accelerator
from accelerate import DistributedDataParallelKwargs
import numpy as np
import random
from collections import OrderedDict
from gector.utils import has_args_add_pooling

def add_labels(model, new):
    """New labels before <PAD> (which must stay last), their output rows copied from <OOV>, which held these fixes until now."""
    cfg = model.config
    new = [label for label in new if label not in cfg.label2id]
    if not new:
        return
    pad, oov = cfg.label2id[cfg.label_pad_token], cfg.label2id[cfg.label_oov_token]
    assert pad == len(cfg.label2id) - 1, "<PAD> is expected last"
    order = [label for label, _ in sorted(cfg.label2id.items(), key=lambda kv: kv[1]) if label != cfg.label_pad_token] + new + [cfg.label_pad_token]
    old = model.label_proj_layer
    layer = torch.nn.Linear(old.in_features, len(order) - 1)
    with torch.no_grad():
        layer.weight[:old.out_features] = old.weight
        layer.bias[:old.out_features] = old.bias
        layer.weight[old.out_features:] = old.weight[oov]
        layer.bias[old.out_features:] = old.bias[oov]
    model.label_proj_layer = layer
    cfg.label2id = {label: i for i, label in enumerate(order)}
    cfg.id2label = {i: label for label, i in cfg.label2id.items()}
    cfg.n_labels = len(order)
    print(f"added labels {new}: {len(order)} labels now", flush=True)



def solve_model_id(model_id):
    if model_id == 'deberta-base':
        return 'microsoft/deberta-base'
    elif model_id == 'deberta-large':
        return 'microsoft/deberta-large'
    else:
        return model_id

SHOW = 50  # progress bar refresh, in steps


def make_loader(dataset, batch_size, shuffle):
    """Batches built in 4 worker processes: the dataset tokenizes each sentence on the fly, which held the GPU back in the main thread.
    The shuffle order still comes from the main process, so the batches are the same as before.
    Over 1.5M rows the batches are built in the main process: each worker touches the whole dataset's pages, which multiplied memory use.
    """
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    workers = 4 if len(dataset) <= 1_500_000 else 0
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers, pin_memory=True, persistent_workers=workers > 0)


def train(
    model,
    loader,
    optimizer,
    lr_scheduler,
    accelerator,
    epoch,
    step_scheduler,
    at_rows=None
):
    # Sums stay on the GPU and the bar updates every SHOW steps: reading a number back each step made the CPU wait for the GPU
    # (13 steps/s and the GPU 42% busy on server CPUs). The logged means are unchanged.
    log = {'loss': 0, 'accuracy': 0, 'accuracy_d': 0}
    model.train()
    pbar = tqdm(loader, total=len(loader), disable=not accelerator.is_main_process)
    for step, batch in enumerate(pbar):
        with accelerator.accumulate(model):
            outputs = model(**batch)
            loss = outputs.loss
            accelerator.backward(loss)
            optimizer.step()
            optimizer.zero_grad()  # after the step: before backward it wiped the other batches of an accumulated step
            if step_scheduler:
                lr_scheduler.step()
            log['loss'] += loss.detach()
            log['accuracy'] += outputs.accuracy.detach()
            log['accuracy_d'] += outputs.accuracy_d.detach()
            # A checkpoint each time the rows seen pass a --save_rows mark; True ends the pass (--stop_rows)
            stop = at_rows and at_rows(batch['input_ids'].shape[0])
            if accelerator.is_main_process and step % SHOW == 0:
                pbar.set_description(f'[Epoch {epoch}] [TRAIN]')
                pbar.set_postfix(OrderedDict(
                    loss=loss.item(),
                    accuracy=outputs.accuracy.item(),
                    accuracy_d=outputs.accuracy_d.item(),
                    lr=optimizer.param_groups[0]['lr']
                ))
        if stop:
            break
    return {k: float(v) / (step + 1) for k, v in log.items()}

@torch.no_grad()
def valid(
    model,
    loader,
    accelerator,
    epoch
):
    log = {
        'loss': 0,
        'accuracy': 0,
        'accuracy_d': 0
    }
    model.eval()
    pbar = tqdm(loader, total=len(loader), disable=not accelerator.is_main_process)
    for batch in pbar:
        outputs = model(**batch)
        log['loss'] += outputs.loss.item()
        log['accuracy'] += outputs.accuracy.item()
        log['accuracy_d'] += outputs.accuracy_d.item()
        if accelerator.is_main_process:
            pbar.set_description(f'[Epoch {epoch}] [VALID]')
            pbar.set_postfix(OrderedDict(
                loss=outputs.loss.item(),
                accuracy=outputs.accuracy.item(),
                accuracy_d=outputs.accuracy_d.item(),
            ))
    return {k:v/len(loader) for k,v in log.items()}

def main(args):
    # To easily specify the model_id 
    args.model_id = solve_model_id(args.model_id)
    print('Start ...')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True  # fp32 training (DeBERTa v1 overflows in bf16), so let the GPU use TF32
    torch.backends.cudnn.allow_tf32 = True
    torch.use_deterministic_algorithms = True

    accelerator = Accelerator(gradient_accumulation_steps=args.accumulation)
    if args.restore_dir is not None:
        tokenizer = AutoTokenizer.from_pretrained(args.restore_dir)
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_id,
            add_prefix_space=True
        )
    tokenizer.add_special_tokens(
        {'additional_special_tokens': ['$START']}
    )

    print('Loading datasets...')
    dataset_args = {
        'input_file': args.train_file,
        'tokenizer': tokenizer,
        'delimeter': args.delimeter,
        'additional_delimeter': args.additional_delimeter,
        'max_length': args.max_len
    }
    train_dataset = load_dataset(**dataset_args)
    dataset_args['input_file'] = args.valid_file
    valid_dataset = load_dataset(**dataset_args)
    if args.restore_dir is not None:
        # If you specify path or id to --restore_dir, the model loads weights and vocab.
        model = restore(args.restore_dir)
        if args.add_labels:
            add_labels(model, args.add_labels.split(','))
    else:
        # Otherwise, the model will be trained from scratch.
        if args.restore_vocab is not None:
            # But you can use existing vocab.
            label2id, d_label2id = load_vocab_from_config(args.restore_vocab)
        elif args.restore_vocab_official is not None:
            label2id, d_label2id = load_vocab_from_official(args.restore_vocab_official)
        else:
            print('Builing vocab...')
            label2id, d_label2id = build_vocab(
                train_dataset,
                n_max_labels=args.n_max_labels,
                n_max_d_labels=2
            )
        gector_config = GECToRConfig(
            model_id=args.model_id,
            label2id=label2id,
            id2label={v: k for k, v in label2id.items()},
            d_label2id=d_label2id,
            p_dropout=args.p_dropout,
            max_length=args.max_len,
            label_smoothing=args.label_smoothing,
            has_add_pooling_layer=has_args_add_pooling(args.model_id)
        )
        model = GECToR(config=gector_config)
    train_dataset.append_vocab(
        model.config.label2id,
        model.config.d_label2id
    )
    valid_dataset.append_vocab(
        model.config.label2id,
        model.config.d_label2id
    )
    print('# instances of train:', len(train_dataset))
    print('# instances of valid:', len(valid_dataset))
    train_loader = make_loader(train_dataset, args.batch_size, shuffle=True)
    valid_loader = make_loader(valid_dataset, args.batch_size, shuffle=False)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )
    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps * args.accumulation,
        num_training_steps=len(train_loader) * (args.n_epochs - args.n_cold_epochs) // args.accumulation,
    )
    model, optimizer, train_loader, valid_loader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_loader, valid_loader, lr_scheduler
    )
    print('Start training...')
    def set_lr(optimizer, lr):
        for param in optimizer.param_groups:
            param['lr'] = lr
    logs = {'argparse': args.__dict__}
    marks, seen = [int(m) for m in args.save_rows.split(',') if m], [0]

    def at_rows(n):
        for m in crossed(seen[0], seen[0] + n, marks):
            if accelerator.is_main_process:
                path = os.path.join(args.save_dir, f'rows{m}')
                accelerator.unwrap_model(model).save_pretrained(path)
                tokenizer.save_pretrained(path)
                print(f'saved {path}', flush=True)
        seen[0] += n
        return args.stop_rows and seen[0] >= args.stop_rows
    for e in range(args.n_epochs):
        accelerator.wait_for_everyone()
        if isinstance(model, DistributedDataParallel):
            module = model.module
        else:
            module = model
        step_scheduler = True
        if e < args.n_cold_epochs:
            module.tune_bert(False)
            set_lr(optimizer, args.cold_lr)
            step_scheduler = False
        elif e == args.n_cold_epochs:
            module.tune_bert(True)
            set_lr(optimizer, args.lr)
        else:
            pass
        print(f'=== Epoch {e} ===')
        train_log = train(
            model,
            train_loader,
            optimizer,
            lr_scheduler,
            accelerator,
            e,
            step_scheduler,
            at_rows if marks or args.stop_rows else None
        )
        valid_log = valid(
            model,
            valid_loader,
            accelerator,
            e
        )
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            path_to_epoch = os.path.join(args.save_dir, f'epoch{e}')
            accelerator.unwrap_model(model).save_pretrained(path_to_epoch)
            tokenizer.save_pretrained(path_to_epoch)
            logs[f'Epoch {e}'] = {
                'train_log': train_log,
                'valid_log': valid_log
            }
            with open(os.path.join(args.save_dir, 'log.json'), 'w') as f:
                json.dump(logs, f, indent=2)
    print('finish')

def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_file', required=True)
    parser.add_argument('--valid_file', required=True)
    parser.add_argument('--model_id', default='bert-base-cased')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--delimeter', default='SEPL|||SEPR')
    parser.add_argument('--additional_delimeter', default='SEPL__SEPR')
    parser.add_argument('--restore_dir')
    parser.add_argument('--restore_vocab')
    parser.add_argument('--add_labels', help='comma-separated labels to add to a restored model, e.g. $SPELL,$SPLIT')
    parser.add_argument('--restore_vocab_official')
    parser.add_argument('--save_dir', required=True)
    parser.add_argument('--max_len', type=int, default=128)
    parser.add_argument('--n_max_labels', type=int, default=5000)
    parser.add_argument('--n_epochs', type=int, default=10)
    parser.add_argument('--p_dropout', type=float, default=0.0)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--cold_lr', type=float, default=1e-3)
    parser.add_argument('--accumulation', type=int, default=1)
    parser.add_argument('--seed', type=int, default=10)
    parser.add_argument('--label_smoothing', type=float, default=0.0)
    parser.add_argument('--n_cold_epochs', type=int, default=2)
    parser.add_argument('--num_warmup_steps', type=int, default=500)
    parser.add_argument('--save_rows', default='', help='comma-separated row counts to save a checkpoint at (rows<N>/), e.g. 125000,250000')
    parser.add_argument('--stop_rows', type=int, default=0, help='end each epoch once this many rows were seen')
    parser.add_argument(
        "--lr_scheduler_type",
        default="constant",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"],
    )
    
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = get_parser()
    main(args)

# bert-base-cased roberta-base deberta-base xlnet-base-cased
# bert-large-cased roberta-large deberta-large xlnet-large-cased
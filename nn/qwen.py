import argparse
import os
import random
import string
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

from nn.common import WHO, chat_groups, cores, event_labels, folds, length_batches, norm, save, splits

LETTERS = list(string.ascii_uppercase)
VERTICAL = {"Goods": "товары", "Transport": "транспорт", "Realty": "недвижимость", "Services": "услуги"}
PROMPT = ("Диалог покупателя и продавца на Авито (категория: {v}). Суммы, которые написал покупатель, "
          "помечены [A]…[/A], [B]…[/B] и т. д.\n"
          "Найди максимальную цену, за которую покупатель сам готов купить: его предложение, бюджет или сумма, "
          "которую он назвал приемлемой. Скидка, доставка, доплата при обмене, чужие цены, даты, количества — не цена. "
          "Если покупатель своей цены не назвал, ответ 0.\n"
          "Ответь одной буквой метки или 0.\n\n{d}")
CHECKPOINTS = Path(__file__).resolve().parent.parent / "weights"


class Builder:
    def __init__(self, tok, max_len, msg_cap=80, event_cap=220):
        self.tok, self.max_len, self.msg_cap, self.event_cap = tok, max_len, msg_cap, event_cap
        self.answer_ids = tok.convert_tokens_to_ids(["0"] + LETTERS)
        assert all(i is not None and i != tok.unk_token_id for i in self.answer_ids)

    def n_tokens(self, text):
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def line(self, side, text, spans):
        out, cur, used = [], 0, []
        for s, e, k in spans:
            if s < cur or k >= len(LETTERS):
                continue
            out += [text[cur:s], f"[{LETTERS[k]}]{text[s:e]}[/{LETTERS[k]}]"]
            used.append(k)
            cur = e
        out.append(text[cur:])
        body = norm("".join(out))
        if not used:
            body = self.tok.decode(self.tok(body, add_special_tokens=False)["input_ids"][:self.msg_cap])
        elif self.n_tokens(body) > self.event_cap:
            first = body.find(f"[{LETTERS[used[0]]}]")
            last = body.rfind(f"[/{LETTERS[used[-1]]}]")
            lo, hi = max(0, first - 250), min(len(body), last + 250)
            body = ("…" if lo else "") + body[lo:hi] + ("…" if hi < len(body) else "")
        return f"{WHO[bool(side)]}: {body}", used

    def chat(self, chat):
        events = cores(chat)
        by_turn = {}
        for k, (turn, s, e) in enumerate(events):
            by_turn.setdefault(turn, []).append((s, e, k))
        lines = [self.line(side, text, sorted(by_turn.get(t, []))) for t, (side, text) in enumerate(chat.messages)]
        cost = [self.n_tokens(line) + 1 for line, _ in lines]
        vertical = VERTICAL.get(chat.vertical, chat.vertical)
        budget = self.max_len - self.n_tokens(PROMPT.format(v=vertical, d="")) - 30
        event_turns = sorted(by_turn)
        rest = [t for t in range(len(lines)) if t not in by_turn]
        rest.sort(key=lambda t: min(abs(t - u) for u in event_turns) if event_turns else -t)
        keep = set()
        for t in event_turns + rest:
            if cost[t] <= budget:
                keep.add(t)
                budget -= cost[t]
        present = np.zeros(len(events), dtype=bool)
        for t in keep:
            present[lines[t][1]] = True
        dialog = "\n".join(lines[t][0] for t in sorted(keep))
        messages = [{"role": "user", "content": PROMPT.format(v=vertical, d=dialog)}]
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        return list(ids), present


def collate(items, pad):
    n = max(len(seq) for seq, _ in items)
    ids = torch.full((len(items), n), pad, dtype=torch.long)
    mask = torch.zeros((len(items), n), dtype=torch.long)
    for i, (seq, _) in enumerate(items):
        ids[i, n - len(seq):] = torch.tensor(seq)
        mask[i, n - len(seq):] = 1
    return ids.cuda(), mask.cuda()


def answer_logp(model, ids, mask, answer_ids, present):
    logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=1, use_cache=False).logits[:, -1, answer_ids]
    allowed = torch.zeros_like(logits, dtype=torch.bool)
    allowed[:, 0] = True
    for i, pres in enumerate(present):
        k = min(len(pres), len(LETTERS))
        allowed[i, 1:k + 1] = torch.as_tensor(pres[:k], device=logits.device)
    return torch.log_softmax(logits.float().masked_fill(~allowed, -1e4), -1)


def load_model(args, train):
    kwargs = dict(dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    if not args.bf16:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    if not train:
        return model
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if args.bf16:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    else:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={"use_reentrant": False})
    config = LoraConfig(r=args.r, lora_alpha=2 * args.r, lora_dropout=0.05, task_type="CAUSAL_LM",
                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


@torch.no_grad()
def predict(model, items, pad, answer_ids, token_budget):
    model.eval()
    p_event = [np.zeros(len(pres), dtype=np.float32) for _, pres in items]
    p_none = np.ones(len(items), dtype=np.float32)
    batches, cur = [], []
    for i in sorted(range(len(items)), key=lambda i: len(items[i][0])):
        if cur and (len(cur) + 1) * len(items[i][0]) > token_budget:
            batches.append(cur)
            cur = []
        cur.append(i)
    batches += [cur] if cur else []
    for b in batches:
        ids, mask = collate([items[i] for i in b], pad)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            probs = answer_logp(model, ids, mask, answer_ids, [items[i][1] for i in b]).exp().cpu().numpy()
        for j, i in enumerate(b):
            k = min(len(items[i][1]), len(LETTERS))
            p_event[i][:k] = probs[j, 1:k + 1] * items[i][1][:k]
            p_none[i] = probs[j, 0]
    return p_event, p_none


def save_checkpoint(path, signature, step, model, opt, sched):
    from peft import get_peft_model_state_dict

    state = {"signature": signature, "step": step, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
             "adapter": get_peft_model_state_dict(model, save_embedding_layers=False),
             "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def restore_checkpoint(path, signature, model, opt, sched):
    from peft import set_peft_model_state_dict

    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["signature"] != signature:
        raise ValueError(f"Чекпоинт {path} от другого запуска")
    result = set_peft_model_state_dict(model, state["adapter"])
    if [k for k in result.missing_keys if "lora_" in k] or result.unexpected_keys:
        raise ValueError(f"Веса LoRA в {path} не совпадают с моделью")
    if state["step"] < signature["n_steps"]:
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
    print(f"  продолжаю с шага {state['step']}/{signature['n_steps']}", flush=True)
    return state["step"]


def train_fold(args, fold, tok, answer_ids, items, labels, evals):
    CHECKPOINTS.mkdir(exist_ok=True)
    checkpoint = CHECKPOINTS / f"{args.name}_fold{fold}.pt"
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = load_model(args, train=True)
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    n_steps = (len(items) + args.bs - 1) // args.bs * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * n_steps), n_steps)
    signature = {k: getattr(args, k) for k in ("model", "name", "n_folds", "epochs", "seed", "lr", "r", "bs",
                                               "micro", "max_len", "bf16")}
    signature.update(fold=fold, n_steps=n_steps, n_items=len(items))
    resume = restore_checkpoint(checkpoint, signature, model, opt, sched) if checkpoint.exists() else 0
    started, step, losses = time.time(), 0, []
    for epoch in range(args.epochs if resume < n_steps else 0):
        model.train()
        for b in length_batches([len(seq) for seq, _ in items], args.bs, rng):
            if step < resume:
                step += 1
                continue
            opt.zero_grad()
            total = 0.0
            for part in (b[i:i + args.micro] for i in range(0, len(b), args.micro)):
                ids, mask = collate([items[i] for i in part], tok.pad_token_id)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logp = answer_logp(model, ids, mask, answer_ids, [items[i][1] for i in part])
                loss = []
                for j, i in enumerate(part):
                    good = [k + 1 for k in labels[i] if k < len(LETTERS)]
                    loss.append(-(torch.logsumexp(logp[j, good], 0) if good else logp[j, 0]))
                loss = torch.stack(loss).sum() / len(b)
                loss.backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            losses.append(total)
            step += 1
            if step % 25 == 0:
                print(f"  шаг {step}/{n_steps}, loss {np.mean(losses[-25:]):.4f}, {time.time() - started:.0f} с",
                      flush=True)
            if step == 1 or step % args.checkpoint_every == 0 or step == n_steps:
                save_checkpoint(checkpoint, signature, step, model, opt, sched)
    del opt, params
    torch.cuda.empty_cache()
    model.save_pretrained(CHECKPOINTS / f"{args.name}_lora_fold{fold}")
    out = [predict(model, e, tok.pad_token_id, answer_ids, args.eval_tokens) for e in evals]
    del model
    torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="имя файлов в features/")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--n_folds", type=int, default=2)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--r", type=int, default=16, help="ранг LoRA")
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--eval_tokens", type=int, default=2048, help="бюджет токенов на батч предсказания")
    p.add_argument("--max_len", type=int, default=768)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action="store_true", help="LoRA без 4-битного квантования")
    p.add_argument("--checkpoint_every", type=int, default=10)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    builder = Builder(tok, args.max_len)
    answer_ids = torch.tensor(builder.answer_ids).cuda()
    chats = splits()
    items = {split: [builder.chat(c) for c in part] for split, part in chats.items()}
    train = chats["train"]
    labels = [set(np.flatnonzero(event_labels(c))) for c in train]
    has_events = np.array([len(pres) > 0 for _, pres in items["train"]])
    missed = np.array([c.target != "NONE" and not lab for c, lab in zip(train, labels)])
    lost = np.array([any(k >= len(LETTERS) or not pres[k] for k in lab)
                     for (_, pres), lab in zip(items["train"], labels)])
    usable = has_events & ~missed & ~lost
    print(f"train {len(train)} чатов, с суммами {has_events.sum()}, в обучение {usable.sum()}", flush=True)
    has = {split: [len(pres) > 0 for _, pres in items[split]] for split in ("val", "test")}
    evals = {split: [it for it, h in zip(items[split], has[split]) if h] for split in has}

    oof_event = [np.zeros(len(pres), dtype=np.float32) for _, pres in items["train"]]
    oof_none = np.ones(len(train), dtype=np.float32)
    val, test = [], []
    for k, (fit_idx, held_idx) in enumerate(folds(chat_groups(train), args.n_folds)):
        fit_idx, held_idx = fit_idx[usable[fit_idx]], held_idx[has_events[held_idx]]
        print(f"фолд {k}: обучение на {len(fit_idx)} чатах, OOF {len(held_idx)}", flush=True)
        (event, none), v, t = train_fold(args, k, tok, answer_ids, [items["train"][i] for i in fit_idx],
                                         [labels[i] for i in fit_idx],
                                         [[items["train"][i] for i in held_idx], evals["val"], evals["test"]])
        for j, i in enumerate(held_idx):
            oof_event[i], oof_none[i] = event[j], none[j]
        val.append(v)
        test.append(t)

    def expand(parts, split):
        event, none, j = [], [], 0
        for h in has[split]:
            if h:
                event.append(np.mean([part[0][j] for part in parts], axis=0))
                none.append(np.mean([part[1][j] for part in parts]))
                j += 1
            else:
                none.append(1.0)
        return (np.concatenate(event) if event else np.zeros(0)), np.array(none)

    save(args.name, "train", np.concatenate(oof_event), oof_none)
    save(args.name, "val", *expand(val, "val"))
    save(args.name, "test", *expand(test, "test"))
    print(f"сохранено: features/{args.name}_*.npy", flush=True)


if __name__ == "__main__":
    main()

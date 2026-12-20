import argparse
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from nn.common import WHO, chat_groups, cores, event_labels, folds, length_batches, norm, save, seed_everything, splits

MARKS = ["[PRICE]", "[/PRICE]"]


class Builder:
    def __init__(self, tok, max_len, msg_cap=80, event_cap=200):
        self.tok, self.max_len, self.msg_cap, self.event_cap = tok, max_len, msg_cap, event_cap
        self.open, self.close = tok.convert_tokens_to_ids(MARKS)

    def ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"] if text else []

    def message(self, side, text, spans):
        ids = self.ids(f"{WHO[bool(side)]}:")
        marks, cur = [], 0
        for s, e, k in spans:
            if s < cur:
                continue
            ids += self.ids(norm(text[cur:s]))
            marks.append((len(ids), k))
            ids += [self.open] + self.ids(norm(text[s:e]))[:16] + [self.close]
            cur = e
        ids += self.ids(norm(text[cur:]))
        if not spans:
            return ids[:self.msg_cap], []
        if len(ids) > self.event_cap and marks:
            lo = max(0, marks[0][0] - 60)
            hi = max(marks[-1][0] + 60, lo + self.event_cap)
            ids = ids[lo:hi]
            marks = [(p - lo, k) for p, k in marks if p - lo < len(ids)]
        return ids, marks

    def chat(self, chat):
        events = cores(chat)
        by_turn = {}
        for k, (turn, s, e) in enumerate(events):
            by_turn.setdefault(turn, []).append((s, e, k))
        msgs = [self.message(side, text, sorted(by_turn.get(t, []))) for t, (side, text) in enumerate(chat.messages)]
        head = self.ids(chat.vertical)
        budget = self.max_len - 3 - len(head)
        event_turns = sorted(by_turn)
        rest = [t for t in range(len(msgs)) if t not in by_turn]
        rest.sort(key=lambda t: min(abs(t - u) for u in event_turns) if event_turns else t)
        keep = set()
        for t in event_turns + rest:
            cost = len(msgs[t][0]) + 1
            if cost <= budget:
                keep.add(t)
                budget -= cost
        ids = [self.tok.cls_token_id] + head + [self.tok.sep_token_id]
        pos = np.full(len(events), -1)
        for t in sorted(keep):
            m_ids, marks = msgs[t]
            for p, k in marks:
                pos[k] = len(ids) + p
            ids += m_ids + [self.tok.sep_token_id]
        ids = ids[:self.max_len]
        pos[pos >= self.max_len] = -1
        return ids, pos


class Model(torch.nn.Module):
    def __init__(self, name, n_tokens, grad_ckpt=False, freeze_emb=False):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name)
        self.enc.resize_token_embeddings(n_tokens)
        if grad_ckpt:
            self.enc.gradient_checkpointing_enable()
        if freeze_emb:
            self.enc.embeddings.word_embeddings.weight.requires_grad_(False)
        h = self.enc.config.hidden_size
        self.price = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(h, 1))
        self.none = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(h, 1))

    def forward(self, ids, mask, rows, cols):
        hidden = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        return self.price(hidden[rows, cols]).squeeze(-1).float(), self.none(hidden[:, 0]).squeeze(-1).float()


def collate(items, pad):
    n = max(len(seq) for seq, _ in items)
    ids = torch.full((len(items), n), pad, dtype=torch.long)
    mask = torch.zeros((len(items), n), dtype=torch.long)
    rows, cols, owner = [], [], []
    for i, (seq, pos) in enumerate(items):
        ids[i, :len(seq)] = torch.tensor(seq)
        mask[i, :len(seq)] = 1
        for k, p in enumerate(pos):
            if p >= 0:
                rows.append(i)
                cols.append(int(p))
                owner.append((i, k))
    return ids.cuda(), mask.cuda(), torch.tensor(rows).cuda(), torch.tensor(cols).cuda(), owner


def per_chat(owner, n):
    out = [[] for _ in range(n)]
    for j, (i, k) in enumerate(owner):
        out[i].append((j, k))
    return out


def chat_loss(price_logit, none_logit, owner, labels):
    losses = []
    for i, marks in enumerate(per_chat(owner, len(labels))):
        logp = torch.log_softmax(torch.cat([price_logit[[j for j, _ in marks]], none_logit[i:i + 1]]), 0)
        good = [m for m, (_, k) in enumerate(marks) if k in labels[i]]
        losses.append(-(torch.logsumexp(logp[good], 0) if good else logp[-1]))
    return torch.stack(losses).mean()


@torch.no_grad()
def predict(model, items, pad, bs=16):
    model.eval()
    p_event = [np.zeros(len(pos), dtype=np.float32) for _, pos in items]
    p_none = np.ones(len(items), dtype=np.float32)
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    for b in (order[i:i + bs] for i in range(0, len(order), bs)):
        ids, mask, rows, cols, owner = collate([items[i] for i in b], pad)
        with torch.autocast("cuda", dtype=torch.float16):
            price, none = model(ids, mask, rows, cols)
        for i, marks in enumerate(per_chat(owner, len(b))):
            probs = torch.softmax(torch.cat([price[[j for j, _ in marks]], none[i:i + 1]]), 0).cpu().numpy()
            for m, (_, k) in enumerate(marks):
                p_event[b[i]][k] = probs[m]
            p_none[b[i]] = probs[-1]
    return p_event, p_none


def train_fold(args, tok, items, labels, evals):
    rng = seed_everything(args.seed)
    model = Model(args.model, len(tok), args.grad_ckpt, args.freeze_emb).cuda()
    heads = list(model.price.parameters()) + list(model.none.parameters())
    opt = torch.optim.AdamW([{"params": [q for q in model.enc.parameters() if q.requires_grad], "lr": args.lr},
                             {"params": heads, "lr": args.lr * 20}], weight_decay=0.01)
    n_steps = (len(items) + args.bs - 1) // args.bs * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * n_steps), n_steps)
    scaler = torch.amp.GradScaler()
    started, step = time.time(), 0
    for epoch in range(args.epochs):
        model.train()
        for b in length_batches([len(seq) for seq, _ in items], args.bs, rng):
            opt.zero_grad()
            for part in (b[i:i + args.micro] for i in range(0, len(b), args.micro)):
                ids, mask, rows, cols, owner = collate([items[i] for i in part], tok.pad_token_id)
                with torch.autocast("cuda", dtype=torch.float16):
                    price, none = model(ids, mask, rows, cols)
                loss = chat_loss(price, none, owner, [labels[i] for i in part]) * len(part) / len(b)
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if step % 200 == 0:
                print(f"  эпоха {epoch}, шаг {step}/{n_steps}, {time.time() - started:.0f} с", flush=True)
            step += 1
    out = [predict(model, e, tok.pad_token_id) for e in evals]
    del model, opt
    torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="имя файлов в features/")
    p.add_argument("--model", default="intfloat/multilingual-e5-base")
    p.add_argument("--n_folds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--micro", type=int, default=8)
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--freeze_emb", action="store_true")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.add_special_tokens({"additional_special_tokens": MARKS})
    builder = Builder(tok, args.max_len)
    chats = splits()
    items = {split: [builder.chat(c) for c in part] for split, part in chats.items()}
    train = chats["train"]
    labels = [set(np.flatnonzero(event_labels(c))) for c in train]
    has_events = np.array([len(pos) > 0 for _, pos in items["train"]])
    missed = np.array([c.target != "NONE" and not lab for c, lab in zip(train, labels)])
    lost = np.array([any(pos[k] < 0 for k in lab) for (_, pos), lab in zip(items["train"], labels)])
    usable = has_events & ~missed & ~lost
    print(f"train {len(train)} чатов, с суммами {has_events.sum()}, в обучение {usable.sum()}", flush=True)

    oof_event = [np.zeros(len(pos), dtype=np.float32) for _, pos in items["train"]]
    oof_none = np.ones(len(train), dtype=np.float32)
    val, test = [], []
    for k, (fit_idx, held_idx) in enumerate(folds(chat_groups(train), args.n_folds)):
        fit_idx, held_idx = fit_idx[usable[fit_idx]], held_idx[has_events[held_idx]]
        print(f"фолд {k}: обучение на {len(fit_idx)} чатах, OOF {len(held_idx)}", flush=True)
        (event, none), v, t = train_fold(args, tok, [items["train"][i] for i in fit_idx], [labels[i] for i in fit_idx],
                                         [[items["train"][i] for i in held_idx], items["val"], items["test"]])
        for j, i in enumerate(held_idx):
            oof_event[i], oof_none[i] = event[j], none[j]
        val.append(v)
        test.append(t)

    def average(parts, split_items):
        event = [np.mean([part[0][i] for part in parts], axis=0) if len(pos) else np.zeros(0, np.float32)
                 for i, (_, pos) in enumerate(split_items)]
        return np.concatenate(event), np.mean([part[1] for part in parts], axis=0)

    save(args.name, "train", np.concatenate(oof_event), oof_none)
    save(args.name, "val", *average(val, items["val"]))
    save(args.name, "test", *average(test, items["test"]))
    print(f"сохранено: features/{args.name}_*.npy", flush=True)


if __name__ == "__main__":
    main()

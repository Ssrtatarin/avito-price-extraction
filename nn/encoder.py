import argparse
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from nn.common import (
    WHO,
    chat_groups,
    cores,
    event_labels,
    events,
    folds,
    length_batches,
    norm,
    save,
    seed_everything,
    splits,
)

MARKS = ["[PRICE]", "[/PRICE]"]


def clip(text, n, keep_end=False):
    text = norm(text)
    return (text[-n:] if keep_end else text[:n]) if len(text) > n else text


class WindowRenderer:

    def __init__(self, tok, max_len):
        self.tok, self.max_len = tok, max_len

    def chat(self, chat):
        rows = []
        for turn, start, end in cores(chat):
            msg = chat.messages[turn][1]
            left, span, right = msg[max(0, start - 200):start], msg[start:end], msg[end:end + 200]
            marked = f"{WHO[False]}: {clip(left, 200, True)} [PRICE] {span} [/PRICE] {clip(right, 200)}"
            before = [f"{WHO[bool(s)]}: {clip(t, 200, True)}" for s, t in chat.messages[max(0, turn - 2):turn]]
            after = [f"{WHO[bool(s)]}: {clip(t, 160)}" for s, t in chat.messages[turn + 1:turn + 2]]
            first = chat.vertical + " | " + " \n ".join(before)
            second = marked + " \n " + " \n ".join(after)
            rows.append(self.tok(first, second, truncation="longest_first", max_length=self.max_len)["input_ids"])
        return rows


class DialogRenderer:

    def __init__(self, tok, max_len, msg_cap=96, left_cap=160, right_cap=96):
        self.tok, self.max_len = tok, max_len
        self.msg_cap, self.left_cap, self.right_cap = msg_cap, left_cap, right_cap
        self.open, self.close = tok.convert_tokens_to_ids(MARKS)
        self.sep = tok.sep_token_id

    def ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def chat(self, chat):
        head = self.ids(chat.vertical)
        msgs = [self.ids(f"{WHO[bool(side)]}: {norm(text)}")[:self.msg_cap] for side, text in chat.messages]
        return [self.event(chat, head, msgs, *event) for event in events(chat)]

    def event(self, chat, head, msgs, turn, start, end):
        text = chat.messages[turn][1]
        left = self.ids(f"{WHO[False]}: {norm(text[:start])}")
        left = left[:3] + left[3:][-self.left_cap:] if len(left) > self.left_cap + 3 else left
        target = left + [self.open] + self.ids(norm(text[start:end]))[:16] + [self.close] + \
            self.ids(norm(text[end:]))[:self.right_cap]
        budget = self.max_len - 2 - len(head) - 1 - len(target)
        lo = hi = turn
        while True:
            grew = False
            for cand in (lo - 1, hi + 1):
                if 0 <= cand < len(msgs) and len(msgs[cand]) + 1 <= budget:
                    budget -= len(msgs[cand]) + 1
                    lo, hi = min(lo, cand), max(hi, cand)
                    grew = True
                elif 0 <= cand < len(msgs):
                    budget = -1
            if not grew or budget < 0:
                break
        body = []
        for k in range(lo, hi + 1):
            body += (target if k == turn else msgs[k]) + [self.sep]
        ids = head + [self.sep] + body[:-1]
        return ([self.tok.cls_token_id] + ids + [self.tok.sep_token_id])[:self.max_len]


def collate(rows, pad):
    n = max(len(r) for r in rows)
    ids = torch.full((len(rows), n), pad, dtype=torch.long)
    mask = torch.zeros((len(rows), n), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r)
        mask[i, :len(r)] = 1
    return ids.cuda(), mask.cuda()


@torch.no_grad()
def predict(model, rows, pad, bs=32):
    model.eval()
    out = np.zeros(len(rows), dtype=np.float32)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    for b in (order[i:i + bs] for i in range(0, len(order), bs)):
        ids, mask = collate([rows[i] for i in b], pad)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=ids, attention_mask=mask).logits.float().squeeze(-1)
        out[b] = torch.sigmoid(logits).cpu().numpy()
    return out


def train_fold(args, tok, rows, labels, evals):
    rng = seed_everything(args.seed)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).cuda()
    model.resize_token_embeddings(len(tok))
    n_steps = (len(rows) + args.bs - 1) // args.bs * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * n_steps), n_steps)
    scaler = torch.amp.GradScaler()
    lossf = torch.nn.BCEWithLogitsLoss()
    started, step = time.time(), 0
    for epoch in range(args.epochs):
        model.train()
        for b in length_batches([len(r) for r in rows], args.bs, rng):
            opt.zero_grad()
            for part in (b[i:i + args.micro] for i in range(0, len(b), args.micro)):
                ids, mask = collate([rows[i] for i in part], tok.pad_token_id)
                y = torch.tensor(labels[part], dtype=torch.float32).cuda()
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(input_ids=ids, attention_mask=mask).logits.float().squeeze(-1)
                    loss = lossf(logits, y) * len(part) / len(b)
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if step % 300 == 0:
                print(f"  эпоха {epoch}, шаг {step}/{n_steps}, loss {loss.item():.4f}, {time.time() - started:.0f} с",
                      flush=True)
            step += 1
    out = [predict(model, e, tok.pad_token_id) for e in evals]
    del model, opt
    torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--context", choices=["window", "dialog"], default="dialog")
    p.add_argument("--name", required=True, help="имя файлов в features/")
    p.add_argument("--model", default="intfloat/multilingual-e5-base")
    p.add_argument("--n_folds", type=int, default=3)
    p.add_argument("--epochs", type=int, help="по умолчанию 2 для window и 3 для dialog")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--bs", type=int, help="по умолчанию 32 для window и 16 для dialog")
    p.add_argument("--micro", type=int, default=8, help="микробатч для накопления градиента")
    p.add_argument("--max_len", type=int, help="по умолчанию 256 для window и 512 для dialog")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    window = args.context == "window"
    args.epochs = args.epochs or (2 if window else 3)
    args.bs = args.bs or (32 if window else 16)
    args.max_len = args.max_len or (256 if window else 512)

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.add_special_tokens({"additional_special_tokens": MARKS})
    renderer = (WindowRenderer if window else DialogRenderer)(tok, args.max_len)
    chats = splits()
    rows = {split: [r for chat in part for r in renderer.chat(chat)] for split, part in chats.items()}
    labels = np.concatenate([event_labels(c) for c in chats["train"]]).astype(np.float32)
    owner = np.concatenate([[i] * len(events(c)) for i, c in enumerate(chats["train"])]).astype(int)
    groups = chat_groups(chats["train"])[owner]
    print(f"события: train {len(labels)} (цен {int(labels.sum())}), val {len(rows['val'])}, test {len(rows['test'])}",
          flush=True)

    oof = np.full(len(labels), np.nan, dtype=np.float32)
    val, test = [], []
    for k, (fit_idx, held_idx) in enumerate(folds(groups, args.n_folds)):
        print(f"фолд {k}: обучение на {len(fit_idx)} событиях, OOF {len(held_idx)}", flush=True)
        held, v, t = train_fold(args, tok, [rows["train"][i] for i in fit_idx], labels[fit_idx],
                                [[rows["train"][i] for i in held_idx], rows["val"], rows["test"]])
        oof[held_idx] = held
        val.append(v)
        test.append(t)
    save(args.name, "train", oof)
    save(args.name, "val", np.mean(val, axis=0))
    save(args.name, "test", np.mean(test, axis=0))
    print(f"сохранено: features/{args.name}_*.npy", flush=True)


if __name__ == "__main__":
    main()

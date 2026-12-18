"""Train GBERT from pretrained XLM-R-large."""
import os
import sys
if "--test-only" in sys.argv:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"

import argparse
import json
import random
from pathlib import Path
import safetensors
import numpy as np
import torch
from torch import nn
import transformers
from transformers import AutoModel


class MacroNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 56))

    def forward(self, x):
        return self.net(x)


class MacroToken(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, 64), nn.GELU(), nn.Dropout(.1),
                                 nn.Linear(64, 128))

    def forward(self, x):
        return self.net(x)


class GBERT(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.bert = AutoModel.from_pretrained(str(backbone))
        assert self.bert.config.hidden_size == 1024 and self.bert.config.num_hidden_layers == 24
        self.text_proj = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(),
                                       nn.Dropout(.1), nn.Linear(256, 56))
        self.macro_nets = nn.ModuleList([MacroNet() for _ in range(6)])
        self.country_emb = nn.Embedding(60, 16)
        self.country_head = nn.Linear(16, 56)
        self.year_emb = nn.Embedding(47, 16)
        self.year_head = nn.Linear(16, 56)
        self.macro_token = MacroToken()
        self.country_to_ctx = nn.Sequential(nn.Linear(16, 128), nn.GELU(), nn.Dropout(.1))
        self.year_to_ctx = nn.Sequential(nn.Linear(16, 128), nn.GELU(), nn.Dropout(.1))
        layer = nn.TransformerEncoderLayer(128, 4, 512, .1, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.ctx_encoder = nn.TransformerEncoder(layer, 2)
        self.ctx_norm = nn.LayerNorm(128)
        self.ctx_to_gamma_beta = nn.Sequential(nn.Linear(128, 2048), nn.Tanh())
        self.ctx_to_bert = nn.Linear(128, 1024)
        self.interaction_head = nn.Sequential(nn.Linear(1024, 256), nn.GELU(),
                                              nn.Dropout(.1), nn.Linear(256, 56))

    def forward(self, ids, mask, macro, country, year):
        cv, yv = self.country_emb(country), self.year_emb(year)
        mt = torch.stack([self.macro_token(macro[:, j:j+1]) for j in range(6)], dim=1)
        tokens = torch.cat([mt, self.country_to_ctx(cv).unsqueeze(1),
                            self.year_to_ctx(yv).unsqueeze(1)], dim=1)
        ctx = self.ctx_norm(self.ctx_encoder(tokens).mean(dim=1))
        h = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0, :]
        gamma, beta = self.ctx_to_gamma_beta(ctx).chunk(2, dim=-1)
        text = self.text_proj(h * (1.0 + gamma) + beta)
        additive = torch.stack([net(macro[:, j:j+1])
                                for j, net in enumerate(self.macro_nets)], dim=0).sum(dim=0)
        country_logits, year_logits = self.country_head(cv), self.year_head(yv)
        interaction = self.interaction_head(h * self.ctx_to_bert(ctx))
        return text + interaction + additive + country_logits + year_logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--backbone", default="xlm-roberta-large",
                        help="Hugging Face model name or local path of the pretrained XLM-R-large weights")
    parser.add_argument("--out", type=Path, default=Path("run"))
    parser.add_argument("--test-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    assert torch.__version__.startswith("1.13.1") and transformers.__version__ == "4.24.0"
    assert np.__version__ == "1.26.4" and torch.cuda.is_available()
    assert safetensors.__version__ == "0.4.5"
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = args.test_only
    torch.backends.cudnn.allow_tf32 = args.test_only
    torch.backends.cudnn.deterministic = args.test_only
    torch.backends.cudnn.benchmark = False
    if not args.test_only:
        torch.cuda.set_per_process_memory_fraction(.8)
    cache, out = args.cache, args.out
    splits = {name: np.load(cache / f"{name}_indices.npy")
              for name in ("train", "validation", "election_test")}
    tr, va, te = (splits[k] for k in ("train", "validation", "election_test"))
    assert (len(tr), len(va), len(te)) == (1718442, 95269, 87635)
    ids = np.load(cache / "xlmr_ids.npy", mmap_mode="r")
    lengths = np.load(cache / "xlmr_lengths.npy", mmap_mode="r")
    with np.load(cache / "features.npz") as z:
        features = {k: z[k] for k in ("macro", "country", "year", "labels")}
    assert ids.shape == (1901346, 128) and np.isfinite(features["macro"]).all()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        print((out / "metrics.json").read_text())
        return
    # from_pretrained must precede head construction: initialization RNG matters.
    model = GBERT(args.backbone)
    model.cuda()

    def batch(rows, final=False):
        text = torch.as_tensor(np.asarray(ids[rows], dtype=np.int64), device="cuda")
        mask = torch.as_tensor(np.arange(128)[None, :] < lengths[rows, None], device="cuda")
        if final:
            mask = mask.long()
        return [text, mask] + [torch.as_tensor(features[k][rows], device="cuda")
                               for k in ("macro", "country", "year")]

    def save():
        saved = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                     progress=state, torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all(), numpy_rng=np.random.get_state(),
                     random_rng=random.getstate())
        torch.save(saved, out / "resume.partial")
        os.replace(out / "resume.partial", out / "resume.pt")

    @torch.no_grad()
    def evaluate(rows, final=False):
        model.eval()
        correct, losses = 0, []
        for start in range(0, len(rows), 128):
            q = rows[start:start+128]
            y = torch.as_tensor(features["labels"][q], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not final):
                logits = model(*batch(q, final=final))
                loss = nn.functional.cross_entropy(logits, y)
            prediction = (logits.float().softmax(-1) if final else logits).argmax(-1)
            correct += int((prediction == y).sum())
            losses.append(float(loss))
        # The last validation batch has equal weight, as in the original run.
        return dict(n=len(rows), correct=correct, accuracy=correct/len(rows),
                    selection_loss_batch_mean=float(np.mean(losses)))

    @torch.no_grad()
    def early_sanity(updates):
        sample = va[np.random.RandomState(731).choice(len(va), 2048, replace=False)]
        result = evaluate(sample)
        text, mask, *_ = batch(tr[:64])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.bert(input_ids=text, attention_mask=mask).last_hidden_state[:, 0, :].float()
        spread = float(h.std(0).norm())
        print(f"sanity update={updates} accuracy={result['accuracy']:.6f} spread={spread:.6f}", flush=True)
        if updates == 128:
            assert not (result["accuracy"] < .15 and spread < 1)
        if updates == 512:
            assert result["accuracy"] > .25 and spread > 5
        model.train()

    if args.test_only:
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu"), strict=True)
        result = evaluate(te, final=True)
        result.pop("selection_loss_batch_mean")
        (out / "metrics.json").write_text(json.dumps(result, indent=2))
        print(f"Correct: {result['correct']:,}/{result['n']:,}")
        print(f"Accuracy: {result['accuracy']:.10%} ({100*result['accuracy']:.2f}%)", flush=True)
        return

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=.01)
    state = dict(epoch=0, next_update=0, best=float("inf"), history=[],
                 running=dict(loss_sum=0., correct=0, n=0))
    if (out / "resume.pt").exists():
        saved = torch.load(out / "resume.pt", map_location="cpu")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["progress"]
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        np.random.set_state(saved["numpy_rng"])
        random.setstate(saved["random_rng"])
        del saved


    for epoch in range(state["epoch"], 5):
        model.train()
        generator = torch.Generator().manual_seed(42 + epoch)
        shuffled = tr[torch.randperm(len(tr), generator=generator).numpy()]
        plan = [shuffled[j:j+256] for j in range(0, len(tr), 256)]
        for update in range(state["next_update"], len(plan)):
            rows = plan[update]
            optimizer.zero_grad()
            loss_total, correct = 0., 0
            for start in range(0, len(rows), 64):
                q = rows[start:start+64]
                y = torch.as_tensor(features["labels"][q], device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(*batch(q))
                    loss = nn.functional.cross_entropy(logits, y, reduction="sum") / len(rows)
                assert torch.isfinite(loss).item()
                loss.backward()
                loss_total += float(loss.detach())
                correct += int((logits.argmax(-1) == y).sum())
            optimizer.step()
            state["running"]["loss_sum"] += loss_total
            state["running"]["correct"] += correct
            state["running"]["n"] += len(rows)
            state["next_update"] = update + 1
            if update % 100 == 0:
                print(f"epoch={epoch+1} update={update}/{len(plan)} loss={loss_total:.6f}", flush=True)
            if (epoch == 0 and update+1 in (100, 128, 512)) or (update+1) % 1000 == 0:
                save()
            if epoch == 0 and update+1 in (128, 512):
                early_sanity(update+1)
        validation = evaluate(va)
        state["history"].append(dict(epoch=epoch+1, validation=validation))
        if validation["selection_loss_batch_mean"] < state["best"]:
            state["best"] = validation["selection_loss_batch_mean"]
            torch.save(model.state_dict(), out / "best.partial")
            os.replace(out / "best.partial", out / "best.pt")
        state.update(epoch=epoch+1, next_update=0, running=dict(loss_sum=0., correct=0, n=0))
        save()
        (out / "history.json").write_text(json.dumps(state["history"], indent=2))
        print(json.dumps(state["history"][-1]), flush=True)

    # Replace this process so final testing starts with a fresh CUDA context.
    os.execv(sys.executable, [sys.executable, str(Path(__file__).resolve()),
                             "--cache", str(cache), "--backbone", str(args.backbone),
                             "--out", str(out), "--test-only"])


if __name__ == "__main__":
    main()


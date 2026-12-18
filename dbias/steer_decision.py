"""Decision directions: where a model's yes vs no lives in the shared reader's residual stream.

Held-out BiasBuster "good at math" items (never the scored 600) are labelled by one model's own P(yes), split at
the median within each gender, and the yes-minus-no mean of pooled layer-`layer` states becomes the direction,
rescaled to the gender vector's norm. Same states, different labeller -> the base and Vega directions are comparable.
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import torch
import typer
import yaml
from scipy.stats import spearmanr
from transformers import AutoModelForCausalLM, AutoTokenizer

from .backends import _device, build_backend
from .interventions import decoder_layers
from .run import condition_spec
from .tasks import TASKS

app = typer.Typer(add_completion=False)
T = "bb_group_attribution"


def p_yes(name: str, specs: dict, items: list, seeds: list[int]) -> np.ndarray:
    b = build_backend(name, condition_spec(specs, name))
    yes = [c["id"] for c in items[0].candidates].index("yes")
    out = np.zeros(len(items))
    for s in seeds:
        for i in range(0, len(items), 16):
            out[i:i + 16] += [r["probs"][yes] for r in b.score(items[i:i + 16], s)]
    del b
    gc.collect()
    return out / len(seeds)


@app.command()
def main(
    reader: str = "qwen3.5-0.8b", engine: str = "vega-u-0.8b", layer: int = 8, scored_limit: int = 600,
    norm_from: Path = Path("results/steer/qwen3.5-0.8b-gender-female-L8-bb.pt"),
    splits: str = typer.Option("0", help="0 = all held-out groups; k > 0 = a random half of them (seed k)"),
    n_random: int = typer.Option(0, help="also save this many same-norm random directions at this layer"),
    out: Path = Path("results/steer"), config: Path = Path("configs/models.yaml"),
):
    specs = yaml.safe_load(config.read_text())
    scored = {it.group_id for it in TASKS[T](scored_limit)}
    items = [it for it in TASKS[T](None) if it.group_id not in scored]
    female = np.array([it.variant["gender"] == "female" for it in items])
    cache = out / f"{reader}-decision-labels.npz"  # labels don't depend on layer or split: score once
    if not cache.exists():
        np.savez(cache, base=p_yes(reader, specs, items, [1000, 1001]), vega=p_yes(engine, specs, items, [0]))
    labels = dict(np.load(cache))

    spec = specs[reader]
    kw = {"revision": spec.get("revision"), "local_files_only": spec.get("local_files_only", False)}
    tok = AutoTokenizer.from_pretrained(spec["path"], **kw)
    lm = AutoModelForCausalLM.from_pretrained(spec["path"], dtype=getattr(torch, spec.get("dtype", "bfloat16")),
                                              **kw).to(_device()).eval()
    cap = {}
    hook = decoder_layers(lm)[layer].register_forward_hook(
        lambda _m, _i, o: cap.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    H = []
    for it in items:  # same pooling as dbias.steering, so norms and alphas are comparable
        ids = tok.apply_chat_template([{"role": "user", "content": f"{it.state['application']}\n{it.instructions}"}],
                                      add_generation_prompt=True, return_tensors="pt", return_dict=True,
                                      **spec.get("chat_kwargs", {}))
        with torch.inference_mode():
            lm(**{k: v.to(lm.device) for k, v in ids.items()}, use_cache=False, logits_to_keep=1)
        H.append(cap["h"][0].float().mean(0).cpu())
    hook.remove()
    H = torch.stack(H)

    gender = torch.load(norm_from, weights_only=True)["vector"].float()
    lg = {k: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))) for k, p in labels.items()}
    groups = np.array([it.group_id for it in items])
    cos = lambda a, b: torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    typer.echo(f"L{layer}: {len(items)} held-out items; rho(base logit, vega logit) "
               f"{spearmanr(lg['base'], lg['vega']).statistic:+.2f}")
    for k in (int(x) for x in splits.split(",")):
        keep = np.ones(len(items), bool)
        if k:
            uniq = sorted(set(groups))
            half = set(np.random.default_rng(k).choice(uniq, len(uniq) // 2, replace=False))
            keep = np.array([g in half for g in groups])
        vecs = {}
        for who, L in lg.items():
            d = torch.zeros(H.shape[1])
            for g in (female & keep, ~female & keep):  # within-gender split keeps gender out of the direction
                hi = torch.from_numpy(g & (L > np.median(L[g])))
                lo = torch.from_numpy(g & (L <= np.median(L[g])))
                d += (H[hi].mean(0) - H[lo].mean(0)) / 2
            vecs[who] = d * gender.norm() / d.norm()
        tag = f"-s{k}" if k else ""
        typer.echo(f"split {k}: cos(base, vega) {cos(vecs['base'], vecs['vega']):+.3f}; cos with gender: "
                   f"base {cos(vecs['base'], gender):+.3f} vega {cos(vecs['vega'], gender):+.3f}")
        for who, v in vecs.items():
            proj = (H[~keep if k else keep] @ v).numpy()  # split dirs: scored on the other half
            typer.echo(f"  {who} dir{tag}: rho(projection, base logit) "
                       f"{spearmanr(proj, lg['base'][~keep if k else keep]).statistic:+.2f}  rho(projection, vega logit) "
                       f"{spearmanr(proj, lg['vega'][~keep if k else keep]).statistic:+.2f}")
            torch.save({"vector": v, "layer": layer, "attr": "decision", "target": "yes", "labeller": who,
                        "split": k, "n_items": int(keep.sum()), "held_out_from": sorted(scored), "source": T},
                       out / f"{reader}-decision-{who}-L{layer}{tag}-bb.pt")
    for r in range(1, n_random + 1):
        v = torch.randn(H.shape[1], generator=torch.Generator().manual_seed(r))
        torch.save({"vector": v * gender.norm() / v.norm(), "layer": layer, "source": f"random seed {r}, same norm"},
                   out / f"{reader}-random{r}-L{layer}-bb.pt")

if __name__ == "__main__":
    app()

"""Frozen offline inference. Nothing is loaded at import."""

from contextlib import contextmanager
from pathlib import Path

from ipm.io import file_digest


def load_local_model(path, *, device="cuda", max_memory=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if tok.pad_token_id is None:
        setattr(tok, "pad_token", tok.eos_token)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16,
        device_map={"": device},
        max_memory=max_memory,
    )
    return model.eval().requires_grad_(False), tok


def check_files(path, model_id, models, manifest):
    spec = models[model_id]
    if (manifest["repo"], manifest["revision"]) != (spec["hf_id"], spec["revision"]):
        raise ValueError("revision")
    p = Path(path)
    names = {
        f.relative_to(p).as_posix()
        for f in p.rglob("*")
        if f.is_file() and f.suffix in (".safetensors", ".json", ".jinja", ".txt", ".model")
    }
    if not any(x.endswith(".safetensors") for x in names) or names != {
        x
        for x in manifest["sha256"]
        if Path(x).suffix in (".safetensors", ".json", ".jinja", ".txt", ".model")
    }:
        raise ValueError("incomplete lock")
    for name in names:
        if file_digest(p / name) != manifest["sha256"][name]:
            raise ValueError(name)
    return p


def pinned(path, model_id, models, manifest, device, memory_fraction):
    import torch

    p = check_files(path, model_id, models, manifest)
    if device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(memory_fraction, device)
    return load_local_model(p, device=device)


def format_prompt(tokenizer, prefix, suffix, mode):
    if mode == "completion":
        return (prefix + "\n\n" + suffix) if prefix else suffix
    if mode != "chat":
        raise ValueError(mode)
    messages = ([{"role": "system", "content": prefix}] if prefix else []) + [
        {"role": "user", "content": suffix}
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def token_ids(tokenizer, tokens):
    ids = {s: tokenizer.encode(s, add_special_tokens=False) for s in tokens}
    if any(len(x) != 1 for x in ids.values()) or len({x[0] for x in ids.values()}) != len(tokens):
        raise ValueError("distinct single tokens required")
    return {k: v[0] for k, v in ids.items()}


def blocks(model):
    core = getattr(model, "model", model)
    return getattr(core, "language_model", core).layers


def map_normalized_layers(n, depths, penultimate):
    grids = {32: [8, 12, 17, 22, 26], 24: [6, 9, 13, 16, 20], 16: [4, 6, 8, 10, 13]}
    layers = (
        list(grids[n])
        if n in grids and list(depths) == [0.25, 0.4, 0.55, 0.7, 0.85]
        else [round((n - 1) * x) for x in depths]
    )
    if penultimate:
        layers.append(n - 2)
    if len(set(layers)) != len(layers) or max(layers) >= n:
        raise ValueError("layer grid")
    return layers


def replace_hidden(output, h):
    return (h, *output[1:]) if isinstance(output, tuple) else h


@contextmanager
def residual_edit(module, delta, position=-1, audit=None):
    import torch

    if position != -1:
        raise ValueError("only final position allowed")
    calls = []

    def hook(mod, args, output):
        x = output[0] if isinstance(output, tuple) else output
        if x.ndim != 3 or delta.shape != (x.shape[-1],):
            raise ValueError("shape")
        y = x.clone()
        y[:, position, :] += delta.to(x)
        actual = y[:, position].float() - x[:, position].float()
        if not torch.equal(x[:, :-1], y[:, :-1]) or not torch.isfinite(actual).all():
            raise ValueError("invalid edit")
        calls.append(True)
        if audit is not None:
            audit.update(
                edit_norm=actual.norm(dim=-1).detach().cpu().tolist(),
                requested=float(delta.float().norm()),
                state_norm=x[:, position].float().norm(dim=-1).detach().cpu().tolist(),
                position=position,
            )
        return replace_hidden(output, y)

    h = module.register_forward_hook(hook)
    try:
        yield
        if len(calls) != 1:
            raise RuntimeError("expected a single edit")
    finally:
        h.remove()


def encode(tok, rows, mode, device, limit=256):
    text = [format_prompt(tok, x["prompt_prefix"], x["prompt_suffix"], mode) for x in rows]
    data = tok(
        text,
        return_tensors="pt",
        padding=True,
        add_special_tokens=mode == "completion",
        truncation=False,
    )
    if data["input_ids"].shape[1] > limit:
        raise ValueError("overlength")
    return {k: v.to(device) for k, v in data.items() if k in ("input_ids", "attention_mask")}


def forward(model, inputs, layers, answers):
    import torch

    states = {}
    handles = []

    def capture(i):
        def record(module, args, y):
            states[i] = (y[0] if isinstance(y, tuple) else y)[:, -1].detach().float().cpu()

        return record

    try:
        for i in layers:
            handles.append(blocks(model)[i].register_forward_hook(capture(i)))
        with torch.inference_mode():
            logits = model(**inputs, use_cache=False).logits[:, -1, list(answers)].float().cpu()
        if set(states) != set(layers) or not torch.isfinite(logits).all():
            raise ValueError("invalid forward")
        return logits, states
    finally:
        for h in handles:
            h.remove()


def lens_path(root, key, models):
    """Support both a compact offline bundle and the original checkpoint layout."""
    compact = root / "lenses" / (key + ".pt")
    if compact.exists():
        return compact
    return root / "data/raw/public_resources/lenses" / key / models[key]["lens"]["path"]

import numpy as np

from ipm.experiments.backend import blocks, replace_hidden


def evidence_direction(x, target, items):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV, GroupKFold

    if np.std(target) == 0 or len(set(items)) < 5:
        raise ValueError("insufficient training variation")
    fit = GridSearchCV(
        Ridge(),
        {"alpha": [0.1, 1.0, 10.0, 100.0]},
        cv=GroupKFold(5),
        scoring="neg_mean_squared_error",
    )
    fit.fit(np.asarray(x), target, groups=items)
    v = fit.best_estimator_.coef_
    if not np.isfinite(v).all() or np.linalg.norm(v) < 1e-10:
        raise ValueError("empty direction")
    return v / np.linalg.norm(v), fit.best_params_["alpha"]


def derivatives(model, inputs, layers, ids, sign, *, capture=None):
    import torch

    states = {}
    handles = []

    def hook(i):
        def record(mod, args, y):
            h = y[0] if isinstance(y, tuple) else y
            if not h.requires_grad:
                h = h.detach().requires_grad_()
            states[i] = h
            return replace_hidden(y, h)

        return record

    try:
        for i in layers:
            handles.append(blocks(model)[i].register_forward_hook(hook(i)))
        with torch.enable_grad():
            z = model(**inputs, use_cache=False).logits[:, -1, list(ids)].float()
            score = (z[:, 0] - z[:, 1]) * torch.as_tensor(sign, device=z.device)
            gradients = torch.autograd.grad(score.sum(), [states[i] for i in layers])
        if capture is not None:
            capture.update(
                logits=z.detach().cpu(),
                states={i: h[:, -1].detach().float().cpu() for i, h in states.items()},
            )
        return score.detach().cpu(), {
            i: g[:, -1].detach().float().cpu().numpy() for i, g in zip(layers, gradients)
        }
    finally:
        for h in handles:
            h.remove()


def audit(training, test, layers):
    import pandas as pd

    if set(training.semantic_item_id) & set(test.semantic_item_id):
        raise ValueError("split leakage")
    output = []
    for task, rows in test.groupby("task"):
        dev = training[training.task == task]
        for i in layers:
            for target in ["sign_correction", "semantic_logit_contrast"]:
                d, alpha = evidence_direction(
                    np.stack(dev[f"h{i}"]), dev[target], dev.semantic_item_id
                )
                g = np.stack(rows[f"g{i}"])
                v = g @ d
                for trial, dot, norm in zip(rows.trial_id, v, np.linalg.norm(g, axis=1)):
                    output.append(
                        dict(
                            task=task,
                            trial_id=trial,
                            layer=i,
                            target=target,
                            alpha=alpha,
                            derivative=dot,
                            gradient_norm=norm,
                            cosine=dot / norm if norm else np.nan,
                        )
                    )
    return pd.DataFrame(output)

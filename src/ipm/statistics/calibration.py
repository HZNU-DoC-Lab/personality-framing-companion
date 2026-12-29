import pandas as pd


def update(d):
    if set(d.split) != {"D"}:
        raise ValueError("development only")
    from .inference import contrasts

    x = contrasts(d.query("type=='primary' and bank=='A' and trait==target and module=='M2'"))
    return (
        x.groupby(["model", "task", "parent", "order"])
        .delta.mean()
        .unstack()
        .groupby(level=[0, 1])
        .apply(
            lambda a: pd.Series(
                dict(mapping_corr=a[0].corr(a[1]), parent_sd=a.mean(axis=1).std(), n=len(a))
            )
        )
    )

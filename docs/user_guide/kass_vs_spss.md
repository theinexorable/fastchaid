# Kass vs SPSS

## Algorithm: the `compat` switch

Where Kass's paper and IBM SPSS Modeler's documented algorithm differ, the
paper is the default; `compat="spss"` follows SPSS so results can be checked
against SPSS Modeler.

| | `compat="kass"` (default) | `compat="spss"` |
|---|---|---|
| Missing values of an ordinal predictor | float: may join any group while merging | set aside, then joined to the most similar group or kept apart, whichever gives the smaller adjusted p-value |
| Degrees of freedom of the pairwise merge tests | d - 1, d = target classes in the node | only the classes present in the two categories compared |
| Re-splitting (step 3) | checks every merged group of 3+ categories | checks only the group just formed |

## Parameter values: SPSS defaults

| Parameter | Default | Kass's paper |
|---|---|---|
| `alpha_merge` | 0.05 | 0.05 |
| `resplit` | False | True |
| `alpha_split_merge` | 0.049 | |
| `alpha_split` | 0.05 | 0.05 |
| `min_parent` | 100 | 0 |
| `min_child` | 50 | 0 |
| `max_depth` | 5 | None |
| `max_nodes` | 1000 | None |

Kass's paper behaviour:

```python
>>> from fastchaid import CHAIDClassifier
>>> kass = CHAIDClassifier(resplit=True, min_parent=0, min_child=0,
...                        max_depth=None, max_nodes=None)

```

Trees can still differ from SPSS Modeler output in details the guide does
not specify (for example tie-breaking); the developer
[design record](../developer/design.md) lists every such choice.

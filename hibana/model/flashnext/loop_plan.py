"""The visit schedule of a looped Flash-Next token (trial; cal/specs/HIBANA_LOOPED_SPEC.md): which layer runs when, under which
cache layer id (`Target.visit_types`), and where the adapter edits the hyper stream."""

from __future__ import annotations

from typing import NamedTuple


class Step(NamedTuple):
    kind: str  # "layer" | "entry"
    index: int  # the checkpoint layer (-1 for an entry)
    vid: int  # the cache layer id of this visit: the layer's own for pass 0, num_layers + n for an extra visit
    p: int  # the pass (0 = the checkpoint's own)
    mix: bool  # the cross-pass mixer runs on the stream before this layer


def visit_plan(num_layers: int, loop: tuple[int, int, int]) -> list[Step]:
    """Prelude and pass 0 as the checkpoint runs them; then, for each extra pass p, the workspace entry and layers start..end-1
    (each preceded by its mixer) on virtual ids `num_layers + (layer - start) + (end - start) * (p - 1)`; then the coda."""
    start, end, passes = loop
    if passes < 1 or not 0 <= start <= end <= num_layers or (passes > 1 and start == end):
        raise ValueError(f"loop {loop} is not (start, end, passes) inside {num_layers} layers")
    steps = [Step("layer", i, i, 0, False) for i in range(end)]
    for p in range(1, passes):
        steps.append(Step("entry", -1, -1, p, False))
        steps += [Step("layer", i, num_layers + (i - start) + (end - start) * (p - 1), p, True) for i in range(start, end)]
    steps += [Step("layer", i, i, 0, False) for i in range(end, num_layers)]
    return steps


def visit_view(layer, vid: int):
    """A decoder layer for an extra visit: the same weights (every tensor and module is shared by reference), but its mixer and its
    sparse-attention indexer carry the visit id, so the cache pools, the indexer's page rows and the verify buffers address the
    visit's own state."""
    import copy
    view = copy.copy(layer)
    view.moe = copy.copy(layer.moe)  # its own `lora`; the experts and router tensors stay shared
    view.mixer = mixer = copy.copy(layer.mixer)
    mixer.layer_id = vid
    indexer = getattr(mixer, "indexer", None)
    if indexer is not None:
        mixer.indexer = indexer = copy.copy(indexer)
        indexer.name = f"qsa.{vid}"
    return view

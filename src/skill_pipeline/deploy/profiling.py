"""Time named sections of a PyTorch policy while it predicts. Used by scripts/deploy/profile_torch_network.py.

A "section" is any method or nn.Module reachable from the policy, named by a dotted path such as
"model.denoise_step" or "model.backbone". SectionTimer replaces that method with a wrapper that records
a start and an end mark around every call, then calls the original. Nothing inside the network changes.

    clock = Clock("cuda")
    timer = SectionTimer(policy, sections, clock)
    policy.predict_action_chunk(batch)
    clock.sync()
    timer.take()        # {"section name": [ms of call 1, ms of call 2, ...]}
    timer.remove()      # put the original methods back
"""

from __future__ import annotations

import functools
import inspect
import time
from collections import Counter, defaultdict

import torch
from torch import nn


def resolve(root, dotted: str):
    """Follow a dotted path from `root` to an attribute.

    Example: resolve(policy, "model.vlm_with_expert.embed_image")
             -> (policy.model.vlm_with_expert, "embed_image", the embed_image method)

    Returns (owner, attribute name, attribute), because the timer needs the owner to replace the attribute.
    Numeric parts index into lists, e.g. "model.encoder.layers.0".
    """
    *path, attr = dotted.split(".")
    owner = root
    for part in path:
        if part.isdigit():
            owner = owner[int(part)]
        else:
            owner = getattr(owner, part)
    if not hasattr(owner, attr):
        where = ".".join(path) or "policy"
        raise AttributeError(f"{type(owner).__name__} (at {where}) has no {attr!r}")
    return owner, attr, getattr(owner, attr)


class Clock:
    """Start and end marks for timing, on the GPU or the CPU.

    GPU: a mark is a CUDA event recorded on the stream. Reading the time between two events needs the GPU
         to have reached them, so call sync() before ms(). The time includes any moment the GPU spends
         waiting for Python to send the next kernel, which is part of the real latency at batch 1.
    CPU: a mark is time.perf_counter().
    """

    def __init__(self, device: str):
        self.cuda = device.startswith("cuda")

    def mark(self):
        """Record the current point in time."""
        if self.cuda:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        return time.perf_counter()

    def ms(self, start, end) -> float:
        """Milliseconds between two marks."""
        if self.cuda:
            return start.elapsed_time(end)
        return (end - start) * 1e3

    def sync(self):
        """Wait until the GPU has finished everything sent to it so far."""
        if self.cuda:
            torch.cuda.synchronize()


class SectionTimer:
    """Wraps the method of every section so each call records (start mark, end mark).

    sections: list of dicts with
        name   label used in the results
        call   dotted path from the policy to a method or nn.Module (a module's forward is timed)
        when   {} = time every call; {"fill_kv_cache": True} = only calls with that argument value
    """

    def __init__(self, policy, sections: list[dict], clock: Clock):
        self.clock = clock
        self.marks = defaultdict(list)   # section name -> [(start, end), ...] since the last take()
        self._undo = []                  # what to put back in remove()
        for section in sections:
            owner, attr, target = resolve(policy, section["call"])
            if isinstance(target, nn.Module):
                # calling module(...) runs module.forward, so that is what gets wrapped
                owner, attr, target = target, "forward", target.forward
            self._wrap(owner, attr, target, section["name"], section["when"])

    def _wrap(self, owner, attr: str, original, name: str, when: dict):
        """Replace owner.<attr> with a timed version of `original`."""
        signature = inspect.signature(original)

        @functools.wraps(original)
        def timed(*args, **kwargs):
            if when and not self._matches(signature, args, kwargs, when):
                return original(*args, **kwargs)        # a call this section does not count
            start = self.clock.mark()
            result = original(*args, **kwargs)
            self.marks[name].append((start, self.clock.mark()))
            return result

        # Remember whether the instance had its own attribute (rare) or used its class's method (usual),
        # so remove() restores exactly the previous state.
        had_own = attr in vars(owner)
        self._undo.append((owner, attr, vars(owner).get(attr), had_own))
        setattr(owner, attr, timed)

    @staticmethod
    def _matches(signature, args, kwargs, when: dict) -> bool:
        """True if the call's arguments have the values in `when`, whether passed by name or position."""
        given = signature.bind_partial(*args, **kwargs).arguments
        return all(given.get(key) == value for key, value in when.items())

    def take(self) -> dict[str, list[float]]:
        """Milliseconds of every call recorded since the last take(), per section. Call clock.sync() first."""
        result = {}
        for name, pairs in self.marks.items():
            result[name] = [self.clock.ms(start, end) for start, end in pairs]
        self.marks.clear()
        return result

    def remove(self):
        """Put every original method back."""
        for owner, attr, old, had_own in reversed(self._undo):
            if had_own:
                setattr(owner, attr, old)
            else:
                delattr(owner, attr)       # the class's method is visible again
        self._undo.clear()


def weight_summary(policy, section: dict) -> dict | None:
    """Size and number format of the weights that belong to a section.

    Which weights: the modules listed in section["params"]; if that list is empty, the section's own
    module (when "call" points to an nn.Module). Returns None when there is nothing to count.
    Shared weights are counted once.
    """
    if section["params"]:
        modules = [resolve(policy, path)[2] for path in section["params"]]
    else:
        target = resolve(policy, section["call"])[2]
        if not isinstance(target, nn.Module):
            return None
        modules = [target]

    params = {}
    for module in modules:
        for p in module.parameters():
            params[id(p)] = p
    params = list(params.values())

    n_total = sum(p.numel() for p in params)
    n_bytes = sum(p.numel() * p.element_size() for p in params)
    per_dtype = Counter()
    for p in params:
        per_dtype[str(p.dtype).replace("torch.", "")] += p.numel()
    return {
        "params_M": round(n_total / 1e6, 2),
        "MB": round(n_bytes / 2**20, 1),
        "dtypes": {dtype: round(n / n_total, 3) for dtype, n in per_dtype.items()} if n_total else {},
    }

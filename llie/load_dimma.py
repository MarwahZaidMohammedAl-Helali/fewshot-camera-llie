"""Load a Dimma Lightning checkpoint with torch's restricted unpickler (weights_only=True), allowlisting only
omegaconf container classes, and return the UNet backbone state dict."""
import re, torch, typing, collections, omegaconf
from omegaconf import ListConfig, DictConfig
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.nodes import AnyNode, ValueNode
def load_backbone(path):
    safe = [ListConfig, DictConfig, ContainerMetadata, Metadata, AnyNode, typing.Any, list, dict, int, collections.defaultdict]
    for _ in range(20):
        try:
            with torch.serialization.safe_globals(safe):
                ck = torch.load(path, map_location="cpu", weights_only=True)
            return {k[9:]: v for k, v in ck["state_dict"].items() if k.startswith("backbone.")}, ck.get("hyper_parameters")
        except Exception as e:
            m = re.search(r"GLOBAL ([\w\.]+) was not", str(e))
            if not m: raise
            name = m.group(1); mod, attr = name.rsplit(".", 1)
            if not (mod.startswith("omegaconf") or mod in ("typing", "builtins", "collections")): raise RuntimeError("refusing " + name)
            import importlib; safe.append(getattr(importlib.import_module(mod), attr)); print("allow", name)
    raise RuntimeError("too many globals")

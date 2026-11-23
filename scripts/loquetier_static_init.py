"""Bound transient PEFT ownership without changing Loquetier's static inference graph."""


def rank_partition(adapters):
    """Static, no arrivals or ID frequency. One shard per native rank for this 7B pool."""
    parts = {}
    for item in adapters:
        parts.setdefault(item["native_max_rank"], []).append(item["id"])
    return [(rank, sorted(ids)) for rank, ids in sorted(parts.items())]


def build_static(base, paths, rank, dtype, device, on_prepared=None):
    from loquetier_src import LoquetierFramework, create_virtual_model
    from loquetier_src.models.mixed_lora import MixedLoraModel

    # A preparation view never executes inference. Its native constructor reads the
    # live PEFT owner's A/B, dropout, scale and rank and builds native NamedLoraLayer
    # objects. Publish GPU pointer tables just once, with the entire static shard.
    class PrepareOnly(MixedLoraModel):
        def _create_and_replace(self, target_module_name, adapters):
            return  # Target replacement is performed on the final, executable view below.

    mixed = MixedLoraModel(create_virtual_model(base), {}, dtype=dtype, device=device,
                           max_rank=rank, apply_scaling="A")
    for aid, path in paths.items():
        owner = LoquetierFramework.load_model(str(path), use_fast=False, torch_dtype=dtype)
        stage = PrepareOnly(base, {aid: owner.base_model}, dtype=dtype, device=device,
                            max_rank=rank, apply_scaling="A")
        if stage.rank != rank or list(stage.adapter_lists) != [aid]:
            raise ValueError("adapter rank or logical identity differs from the static shard")
        mixed.adapter_lists[aid] = stage.adapter_lists[aid]
        for module, layers in stage.target_module_saves.items():
            if len(layers) != 1 or layers[0].adapter_name != aid:
                raise ValueError("unbound Loquetier layer in static preparation")
            mixed.target_module_saves.setdefault(module, []).append(layers[0])
        del stage, owner
        if on_prepared:
            on_prepared(aid)
    mixed._update_lora_name_to_id()
    for module, layers in mixed.target_module_saves.items():
        if [layer.adapter_name for layer in layers] != list(paths):
            raise ValueError("this homogeneous module shard must preserve every native adapter ID")
        mixed._create_and_replace(module, layers)
    return mixed

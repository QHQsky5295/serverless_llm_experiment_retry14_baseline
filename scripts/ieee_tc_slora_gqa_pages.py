"""TP1 native S-LoRA adapter/KV page geometry. Installed only in a dedicated source view."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Layout:
    hidden: int
    heads: int
    kv_heads: int

    @classmethod
    def from_config(cls, config, world_size=1):
        obj = cls(config["hidden_size"], config["num_attention_heads"], config["num_key_value_heads"])
        if (world_size != 1 or any(type(n) is not int or n <= 0 for n in
                                   (obj.hidden, obj.heads, obj.kv_heads))
                or obj.hidden % obj.heads or obj.heads % obj.kv_heads or obj.heads <= obj.kv_heads):
            raise ValueError("native GQA page view requires an integral TP1 grouped-query layout")
        return obj

    @property
    def page(self):
        return self.hidden // self.heads * self.kv_heads

    @property
    def slots_per_rank(self):
        return 4 * (self.hidden // self.page)

    def slots(self, rank):
        if type(rank) is not int or rank not in (8, 16):
            raise ValueError("the measured adapter inventory has only FP16 rank 8 and rank 16")
        return rank * self.slots_per_rank

    def output(self, projection):
        return (self.hidden, self.page, self.page, self.hidden)[projection]


def require_native_mode(params, world_size):
    if (world_size != 1 or params.swap is not True or params.scheduler != "slora"
            or params.batch_num_adapters is not None or any(getattr(params, flag) for flag in
                ("enable_abort", "bmm", "dummy", "no_lora_swap", "no_lora",
                 "no_lora_compute", "no_kernel", "no_mem_pool"))):
        raise ValueError("this source view is exclusively for native S-LoRA TP1 unified paging")


def pack_layer(layer, weights, *, pin=True):
    """One persistent host storage. Rows are A[rank,input], B[output,rank], not B.T."""
    import torch
    layout = Layout.from_config(layer.network_config, layer.world_size_)
    rank = layer.lora_config["r"]
    slots = layout.slots(rank)
    packed = torch.zeros((2, slots, layout.kv_heads, layout.hidden // layout.heads),
                         dtype=torch.float16, device="cpu", pin_memory=pin)
    prefix = next(iter(weights)).partition("layers.")[0] + f"layers.{layer.layer_num_}.self_attn."
    pitch = slots // 4
    for proj, name in enumerate("qkvo"):
        for side, letter, shape in ((0, "A", (rank, layout.hidden)), (1, "B", (layout.output(proj), rank))):
            src = weights[prefix + f"{name}_proj.lora_{letter}.weight"]
            if src.device.type != "cpu" or not src.is_floating_point() or tuple(src.shape) != shape:
                raise ValueError(f"invalid {name}.{letter} matrix: expected {shape}, got {tuple(src.shape)}")
            view = packed[side, proj*pitch:(proj+1)*pitch].view(-1)[:src.numel()].view(shape)
            view.copy_(src)
            setattr(layer, f"{name}_lora_{letter}_home", view.T)
            setattr(layer, f"{name}_lora_{letter}", None)
    layer.w_combined_home = packed
    layer.w_combined = None


def copy_side(buffers, adapter, loc, side):
    """Scatter a single host transfer per layer/side into the original allocator's resident cells."""
    if side not in (0, 1) or len(buffers) != len(adapter.layers):
        raise ValueError("invalid unified buffer side/layer count")
    for pool, layer in zip(buffers, adapter.layers):
        src = layer.w_combined_home[side]
        if (src.shape[0] != loc.numel() or pool.shape[1:] != src.shape[1:]
                or src.dtype != pool.dtype or pool.device != loc.device):
            raise ValueError("allocator extent or key/value shape does not match adapter geometry")
        pool.index_copy_(0, loc.long(), src.to(pool.device, non_blocking=True))

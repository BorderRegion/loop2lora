"""Release oversized QKV and rotated-QK storage after full-depth Huginn prefill."""
from functools import cache


@cache
def _prefill_owned_class(native):
    class PrefillOwnedCache(native):
        def update(self, key_states, value_states, step_idx_tensor, lookup_strategy=None):
            keys, values = super().update(key_states, value_states, step_idx_tensor, lookup_strategy)
            length = key_states.shape[-2]
            if (self.lookup_strategy == "full" and lookup_strategy in (None, "full")
                    and length > 1 and keys.shape[-2] == length):
                # The native stack already materialized both histories in the
                # exact layout consumed by this attention call. Reassign a
                # whole first block only. Binding a lone appended token to the
                # full returned stack would keep a new history per decode step.
                step = int(step_idx_tensor)
                self.key_cache[step] = dict(zip(self.key_cache[step], keys.unbind(-2), strict=True))
                self.value_cache[step] = dict(zip(self.value_cache[step], values.unbind(-2), strict=True))
            return keys, values

    return PrefillOwnedCache


def full_cache(model_source, storage="native"):
    native = model_source.HuginnDynamicCache
    if storage == "prefill-owned":
        return _prefill_owned_class(native)(lookup_strategy="full")
    if storage == "native":
        return native(lookup_strategy="full")
    raise ValueError(f"Unknown Huginn storage policy {storage}")

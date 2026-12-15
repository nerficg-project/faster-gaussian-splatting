"""FasterGSBasis/utils.py"""


import torch


def enable_expandable_segments() -> bool:
    """Return True if 'expandable_segments' allocator feature is available on this device."""
    torch.cuda.memory._set_allocator_settings('expandable_segments:True')
    with torch.cuda.stream(torch.cuda.Stream()):  # fresh stream has no cached blocks, so this forces a new segment
        torch.empty(1, device='cuda')
    return any(segment['is_expandable'] for segment in torch.cuda.memory_snapshot())

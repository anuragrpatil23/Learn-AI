def edit(weights, lens):
    """Adds zero, so the weights are only written down (edits/<n>-before.pt)."""
    name = "blocks.9.down.weight"
    return {"add": {name: 0 * weights[name]}}

def edit(weights, lens):
    """Trial: make the last block's MLP write 2% stronger, worked out on the weights as they are now."""
    name = "blocks.9.down.weight"
    return {"add": {name: 0.02 * weights[name]}}

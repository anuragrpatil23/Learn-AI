"""Check that flex_attention with the per-question mask gives the same scores as the dense mask (CUDA).
  python check_flex.py
"""
import numpy as np, torch
import model as Mo
from train import Synthetic, pack

torch.manual_seed(0)
dev = "cuda"
net = Mo.GPT(Mo.Config(vocab=354, **Mo.SIZES["30m"])).to(dev).eval()
sp = Synthetic(354, n=20000)
b, _ = pack(sp, np.arange(sp.n), 0, 8)
x = torch.from_numpy(b["x"]).to(dev); doc = torch.from_numpy(b["doc"]).to(dev)
with torch.no_grad():
    a = net(x, Mo.doc_mask(doc, True))
    d = net(x, Mo.doc_mask(doc, False))
    cnet = torch.compile(net)
    c = cnet(x, Mo.doc_mask(doc, True))
print("flex vs dense, max abs diff:", (a - d).abs().max().item(), "compiled flex vs dense:", (c - d).abs().max().item(),
      "score scale:", d.abs().max().item())

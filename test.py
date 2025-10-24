import torch, torch_directml
dml = torch_directml.device()
x = torch.tensor([1.]).to(dml); y = torch.tensor([2.]).to(dml)
print((x+y).item())  # should print 3.0
print("Torch:", torch.__version__)

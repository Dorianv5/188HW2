import sys, numpy as np, torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader, TensorDataset

def get_task_metadata(): return {}
def set_seed(seed=42): torch.manual_seed(seed); np.random.seed(seed)
def get_device(): return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def make_dataloaders(n=1000):
    X = np.random.randn(n, 10)
    split=int(0.8*n)
    return (
        DataLoader(TensorDataset(torch.FloatTensor(X[:split]),torch.FloatTensor(X[:split])),32,True),
        DataLoader(TensorDataset(torch.FloatTensor(X[split:]),torch.FloatTensor(X[split:])),32)
    )

class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Linear(10,3)
        self.dec = nn.Linear(3,10)
    def forward(self,x):
        z = self.enc(x)
        return self.dec(z), z

def build_model(device=None): return AE().to(device or get_device())

def train(model, loader, device):
    opt=optim.Adam(model.parameters(), lr=0.01)
    for _ in range(100):
        for x,_ in loader:
            x=x.to(device)
            opt.zero_grad()
            recon,z=model(x)
            loss = ((recon-x)**2).mean() + 0.01*torch.abs(z).mean()
            loss.backward()
            opt.step()

def evaluate(model, loader, device):
    xs, preds, zs = [], [], []
    with torch.no_grad():
        for x,_ in loader:
            x=x.to(device)
            recon,z=model(x)
            xs.append(x.cpu().numpy())
            preds.append(recon.cpu().numpy())
            zs.append(z.cpu().numpy())
    X=np.vstack(xs); P=np.vstack(preds); Z=np.vstack(zs)
    return {
        "mse": mean_squared_error(X,P),
        "sparsity": np.mean(np.abs(Z) < 0.1)
    }

def predict(*a, **k): pass
def save_artifacts(*a, **k): pass

if __name__ == "__main__":
    set_seed()
    device=get_device()
    train_loader,val_loader=make_dataloaders()

    model=build_model(device)
    train(model,train_loader,device)

    metrics=evaluate(model,val_loader,device)
    print(metrics)

    success = metrics["sparsity"] > 0.3 and metrics["mse"] < 2.0
    sys.exit(0 if success else 1)
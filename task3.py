import sys, numpy as np, torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, TensorDataset

def get_task_metadata(): return {}
def set_seed(seed=42): torch.manual_seed(seed); np.random.seed(seed)
def get_device(): return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def make_dataloaders(n=1000):
    X = np.random.randn(n, 4)
    y = (X[:,0]*X[:,1] > 0).astype(int)
    split = int(0.8*n)
    return (
        DataLoader(TensorDataset(torch.FloatTensor(X[:split]), torch.LongTensor(y[:split])),32,True),
        DataLoader(TensorDataset(torch.FloatTensor(X[split:]), torch.LongTensor(y[split:])),32)
    )

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(4,16), nn.ReLU())
        self.head = nn.Linear(16,2)
    def forward(self,x): return self.head(self.enc(x))

def build_model(device=None): return MLP().to(device or get_device())

def train(model, loader, device):
    opt = optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(100):
        for x,y in loader:
            x,y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()

def evaluate(model, loader, device):
    ys,preds=[],[]
    with torch.no_grad():
        for x,y in loader:
            x=x.to(device)
            p=model(x).argmax(1).cpu().numpy()
            preds.append(p); ys.append(y.numpy())
    return accuracy_score(np.concatenate(ys), np.concatenate(preds))

def predict(*a, **k): pass
def save_artifacts(*a, **k): pass

if __name__ == "__main__":
    set_seed()
    device=get_device()
    train_loader,val_loader=make_dataloaders()

    model=build_model(device)
    train(model,train_loader,device)

    acc = evaluate(model,val_loader,device)

    print("MLP acc:", acc)

    sys.exit(0 if acc > 0.8 else 1)
import sys, numpy as np, torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

def get_task_metadata(): return {}
def set_seed(seed=42): torch.manual_seed(seed); np.random.seed(seed)
def get_device(): return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def make_dataloaders(n=1000):
    X = np.random.randn(n, 2)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    # flip 20% labels
    flip = np.random.choice(n, int(0.2*n), replace=False)
    y[flip] = 1 - y[flip]

    split = int(0.8*n)
    train = TensorDataset(torch.FloatTensor(X[:split]), torch.LongTensor(y[:split]))
    val = TensorDataset(torch.FloatTensor(X[split:]), torch.LongTensor(y[split:]))

    return DataLoader(train, 32, True), DataLoader(val, 32)

def build_model(device=None):
    return nn.Linear(2, 2).to(device or get_device())

def train(model, loader, loss_fn, device):
    opt = optim.Adam(model.parameters(), lr=0.01)
    for _ in range(100):
        for x,y in loader:
            x,y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()

def evaluate(model, loader, device):
    ys, preds = [], []
    with torch.no_grad():
        for x,y in loader:
            x = x.to(device)
            p = model(x).argmax(dim=1).cpu().numpy()
            preds.append(p)
            ys.append(y.numpy())
    y = np.concatenate(ys)
    p = np.concatenate(preds)
    return {
        "acc": accuracy_score(y,p),
        "f1": f1_score(y,p)
    }

def predict(*a, **k): pass
def save_artifacts(*a, **k): pass

if __name__ == "__main__":
    set_seed()
    device = get_device()
    train_loader, val_loader = make_dataloaders()

    # baseline
    m1 = build_model(device)
    train(m1, train_loader, nn.CrossEntropyLoss(), device)
    base = evaluate(m1, val_loader, device)

    # label smoothing
    m2 = build_model(device)
    loss = nn.CrossEntropyLoss(label_smoothing=0.1)
    train(m2, train_loader, loss, device)
    smooth = evaluate(m2, val_loader, device)

    print("Base:", base)
    print("Smooth:", smooth)

    sys.exit(0 if smooth["f1"] > base["f1"] else 1)
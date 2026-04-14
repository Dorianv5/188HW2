import os, sys, json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset

def get_task_metadata():
    return {"task": "huber_regression"}

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def make_dataloaders(n=1000):
    X = np.random.randn(n, 1)
    y = 4 * X + np.random.randn(n, 1)

    # inject outliers
    idx = np.random.choice(n, int(0.1 * n), replace=False)
    y[idx] += np.random.randn(len(idx), 1) * 20

    split = int(0.8 * n)
    train = TensorDataset(torch.FloatTensor(X[:split]), torch.FloatTensor(y[:split]))
    val = TensorDataset(torch.FloatTensor(X[split:]), torch.FloatTensor(y[split:]))

    return DataLoader(train, 32, True), DataLoader(val, 32)

def build_model(device=None):
    model = nn.Linear(1, 1)
    return model.to(device or get_device())

def train(model, loader, loss_fn, device):
    opt = optim.Adam(model.parameters(), lr=0.01)
    for _ in range(100):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()

def evaluate(model, loader, device):
    model.eval()
    ys, preds = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            pred = model(x).cpu().numpy()
            preds.append(pred)
            ys.append(y.numpy())
    y = np.vstack(ys)
    p = np.vstack(preds)
    return {
        "mse": mean_squared_error(y, p),
        "r2": r2_score(y, p)
    }

def predict(model, X, device):
    return model(torch.FloatTensor(X).to(device)).cpu().detach().numpy()

def save_artifacts(*args, **kwargs):
    pass

if __name__ == "__main__":
    set_seed()
    device = get_device()

    train_loader, val_loader = make_dataloaders()

    # MSE model
    m1 = build_model(device)
    train(m1, train_loader, nn.MSELoss(), device)
    mse_metrics = evaluate(m1, val_loader, device)

    # Huber model
    m2 = build_model(device)
    train(m2, train_loader, nn.HuberLoss(delta=1.0), device)
    huber_metrics = evaluate(m2, val_loader, device)

    print("MSE:", mse_metrics)
    print("Huber:", huber_metrics)

    success = huber_metrics["mse"] < mse_metrics["mse"]
    sys.exit(0 if success else 1)
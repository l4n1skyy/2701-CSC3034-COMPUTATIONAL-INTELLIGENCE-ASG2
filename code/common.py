"""Shared pieces: dataset loading, the neural network, and file locations."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"

CLASSES = ["Move-Forward", "Slight-Right-Turn", "Sharp-Right-Turn", "Slight-Left-Turn"]
SENSOR_SETS = (2, 4, 24)

# 0-based columns of the 24-sensor file whose minimum gives each "simplified
# distance". We matched these against sensor_readings_4.data: front, left and
# right match every row, back matches about 87% of rows.
ARCS = {
    "front": [10, 11, 12, 13, 14],  # US11-US15
    "left": [17, 18, 19],           # US18-US20
    "right": [4, 5, 6, 7, 8],       # US5-US9
    "back": [22, 23, 0],            # US23, US24, US1
}


def load(n_sensors):
    """Return (readings, class indices) in the order they were recorded."""
    rows = [line.split(",") for line in (DATA / f"sensor_readings_{n_sensors}.data").read_text().split()]
    x = np.array([r[:-1] for r in rows], dtype=np.float32)
    y = np.array([CLASSES.index(r[-1]) for r in rows])
    return x, y


def make_net(n_inputs, hidden):
    """Feedforward network: ReLU hidden layers, 4 outputs (softmax is applied in the loss)."""
    layers, width = [], n_inputs
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ReLU()]
        width = h
    layers.append(nn.Linear(width, len(CLASSES)))
    return nn.Sequential(*layers)


def predict(net, mean, std, x):
    with torch.no_grad():
        return net(torch.from_numpy((x - mean) / std).float()).argmax(1).numpy()


def save_model(path, net, hidden, mean, std):
    torch.save({"state": net.state_dict(), "hidden": list(hidden),
                "mean": mean.tolist(), "std": std.tolist()}, path)


def load_model(path):
    d = torch.load(path, weights_only=True)
    net = make_net(len(d["mean"]), d["hidden"])
    net.load_state_dict(d["state"])
    net.eval()
    return net, np.array(d["mean"], np.float32), np.array(d["std"], np.float32)

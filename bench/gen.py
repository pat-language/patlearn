"""The benchmark's data: the stats benchmark's microbiome table (500
samples x 5000 taxa, two cohorts; synthetic counts drawn from a fixed
seed by bench/stats/gen.py of the pat repository) as CLR-transformed
.npy files.

    python3 bench/stats/gen.py    # in pat's repository: /tmp/statsbench/data.csv
    python3 gen.py
"""
import numpy as np
d = np.genfromtxt("/tmp/statsbench/data.csv", delimiter=",", skip_header=1, dtype=str)
y = (d[:, 1] == "IBD").astype(float)
c = d[:, 3:].astype(float)
l = np.log(np.where(c == 0, 0.5, c))
x = l - l.mean(axis=1, keepdims=True)
np.save("/tmp/statsbench/lx.npy", x)
np.save("/tmp/statsbench/ly.npy", y)
print(x.shape, y.mean())

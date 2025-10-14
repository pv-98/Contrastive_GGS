import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleAEAlpha(nn.Module):
    def __init__(self, dim, hidden_dims=(256, 128)):
        super().__init__()
        enc_layers = []
        prev = dim
        for h in hidden_dims:
            enc_layers.append(nn.Linear(prev, h))
            enc_layers.append(nn.ReLU(inplace=True))
            prev = h
        bottleneck = prev
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers = []
        for h in reversed(hidden_dims):
            dec_layers.append(nn.Linear(prev, h))
            dec_layers.append(nn.ReLU(inplace=True))
            prev = h
        dec_layers.append(nn.Linear(prev, dim))
        self.decoder = nn.Sequential(*dec_layers)
        self.ln = nn.LayerNorm(dim)

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return self.ln(out)

class ImaginationModule(nn.Module):
    def __init__(self, feat_dim, inv_dim=None, num_stages=5, alpha_hidden=(256, 128), project_H=True):
        super().__init__()
        self.feat_dim = feat_dim
        self.inv_dim = inv_dim if inv_dim is not None else feat_dim
        if project_H and self.inv_dim != self.feat_dim:
            self.project_H = nn.Linear(self.inv_dim, self.feat_dim)
        else:
            self.project_H = None
        self.alphas = nn.ModuleList([
            SimpleAEAlpha(dim=feat_dim, hidden_dims=alpha_hidden)
            for _ in range(num_stages)
        ])
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, h_prime, H_prime):
        if self.project_H is not None:
            Hp = self.project_H(H_prime)
        else:
            Hp = H_prime
        for i, alpha in enumerate(self.alphas):
            if i == 0:
                inp = Hp + h_prime
            else:
                inp = Hp + delta
            delta = alpha(inp)
            delta = self.scale * delta
        return delta  # Δz_M

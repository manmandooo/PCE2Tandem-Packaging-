import torch
import torch.nn as nn


class CondVAE_XgivenY(nn.Module):
    def __init__(self, x_dim, y_dim, z_dim=8, h=128):
        super().__init__()

        self.enc = nn.Sequential(
            nn.Linear(x_dim + y_dim, h),
            nn.ReLU(),
            nn.Linear(h, h),
            nn.ReLU(),
        )

        self.mu = nn.Linear(h, z_dim)
        self.logvar = nn.Linear(h, z_dim)

        self.dec = nn.Sequential(
            nn.Linear(z_dim + y_dim, h),
            nn.ReLU(),
            nn.Linear(h, h),
            nn.ReLU(),
            nn.Linear(h, x_dim),
        )

    def encode(self, x, y):
        h = self.enc(torch.cat([x, y], dim=1))
        return self.mu(h), self.logvar(h)

    def reparam(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, y):
        return self.dec(torch.cat([z, y], dim=1))

    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        z = self.reparam(mu, logvar)
        xhat = self.decode(z, y)
        return xhat, mu, logvar


class CondVAE_YgivenP(nn.Module):
    def __init__(
        self,
        p_dim=1,
        y_dim=4,
        z_dim=6,
        h=128,
        voc_min=0.0,
        voc_max=2.0,
        ff_min=0.0,
        ff_max=100.0,
        pvk_min=0.0,
        pvk_max=30.0,
        si_min=0.0,
        si_max=30.0,
        y_mean=None,
        y_scale=None
    ):
        super().__init__()

        self.voc_min = float(voc_min)
        self.voc_max = float(voc_max)
        self.ff_min = float(ff_min)
        self.ff_max = float(ff_max)
        self.pvk_min = float(pvk_min)
        self.pvk_max = float(pvk_max)
        self.si_min = float(si_min)
        self.si_max = float(si_max)

        if y_mean is None:
            y_mean = torch.zeros(y_dim)
        if y_scale is None:
            y_scale = torch.ones(y_dim)

        self.register_buffer(
            "y_mean",
            torch.tensor(y_mean, dtype=torch.float32).view(1, -1)
        )

        self.register_buffer(
            "y_scale",
            torch.tensor(y_scale, dtype=torch.float32).view(1, -1)
        )

        self.enc = nn.Sequential(
            nn.Linear(p_dim + y_dim, h),
            nn.ReLU(),
            nn.Linear(h, h),
            nn.ReLU(),
        )

        self.mu = nn.Linear(h, z_dim)
        self.logvar = nn.Linear(h, z_dim)

        self.dec = nn.Sequential(
            nn.Linear(z_dim + p_dim, h),
            nn.ReLU(),
            nn.Linear(h, h),
            nn.ReLU(),
            nn.Linear(h, y_dim),
        )

    def encode(self, p, y_n_true):
        h = self.enc(torch.cat([p, y_n_true], dim=1))
        return self.mu(h), self.logvar(h)

    def reparam(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, p):
        a = self.dec(torch.cat([z, p], dim=1))
        s = torch.sigmoid(a)

        voc = self.voc_min + (self.voc_max - self.voc_min) * s[:, 0:1]
        ff = self.ff_min + (self.ff_max - self.ff_min) * s[:, 1:2]
        pvk = self.pvk_min + (self.pvk_max - self.pvk_min) * s[:, 2:3]
        si = self.si_min + (self.si_max - self.si_min) * s[:, 3:4]

        y_raw = torch.cat([voc, ff, pvk, si], dim=1)
        y_n = (y_raw - self.y_mean) / self.y_scale

        return y_n

    def forward(self, p, y_n_true):
        mu, logvar = self.encode(p, y_n_true)
        z = self.reparam(mu, logvar)
        y_n_hat = self.decode(z, p)
        return y_n_hat, mu, logvar
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader, TensorDataset, random_split
from cif_im_module import ImaginationModule
from torchinfo import summary
import random
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import os



def set_seed(seed=42):
    random.seed(seed)                  # Python random
    np.random.seed(seed)               # Numpy random
    torch.manual_seed(seed)            # CPU seed
    torch.cuda.manual_seed(seed)       # Current GPU
    torch.cuda.manual_seed_all(seed)   # All GPUs

    # Ensure deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"



class LSTMEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim=128):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden_dim, batch_first=True)
        self.hidden_dim = hidden_dim

    def forward(self, x):
        # Accept (B, F) or (B, T, F)
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (B, 1, F)
        out, _ = self.lstm(x)   # (B, T, H)
        return out.max(dim=1)[0]  # (B, H) temporal max-pool


class ProjectionHead(nn.Module):
    def __init__(self, in_dim, hidden=128, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LeakyReLU(0.2),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, out_dim),
            nn.LeakyReLU(0.2)
        )
    def forward(self, x):
        return self.net(x)


def nt_xent_loss(X, Y, temperature=0.5):
    """
    InfoNCE for a pair of batches X (B, D) and Y (B, D) with aligned positives (same index).
    """
    sim = F.cosine_similarity(X.unsqueeze(1), Y.unsqueeze(0), dim=2)  # (B, B)
    numerator = torch.exp(torch.diag(sim) / temperature)              # (B,)
    exp_sim = torch.exp(sim / temperature)                            # (B, B)
    denom = exp_sim.sum(dim=1) - torch.exp(torch.diag(sim) / temperature)
    loss_i = -torch.log(numerator / denom.clamp(min=1e-8))

    sim2 = F.cosine_similarity(Y.unsqueeze(1), X.unsqueeze(0), dim=2)  # (B, B)
    numerator2 = torch.exp(torch.diag(sim2) / temperature)
    exp_sim2 = torch.exp(sim2 / temperature)
    denom2 = exp_sim2.sum(dim=1) - torch.exp(torch.diag(sim2) / temperature)
    loss_j = -torch.log(numerator2 / denom2.clamp(min=1e-8))

    return 0.5 * (loss_i.mean() + loss_j.mean())


def average_pairwise_contrastive(Z_list, temperature=0.5):
    """
    Average NT-Xent across all unordered pairs from a list of projected invariances.
    Z_list: list of tensors each (B, D)
    """
    n = len(Z_list)
    losses = []
    for i in range(n):
        for j in range(i + 1, n):
            losses.append(nt_xent_loss(Z_list[i], Z_list[j], temperature))
    return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=Z_list[0].device)




class CIF_MMIN_4Mod(nn.Module):
    def __init__(self, dim_abd, dim_acc, dim_ecg, dim_tho, hidden=128, num_classes=2):
        super().__init__()
        self.hidden = hidden
        self.modalities = ["abd", "acc", "ecg", "tho"]

        # Modality encoders (feature encoders)
        self.enc = nn.ModuleDict({
            "abd": LSTMEncoder(dim_abd, hidden_dim=hidden),
            "acc": LSTMEncoder(dim_acc, hidden_dim=hidden),
            "ecg": LSTMEncoder(dim_ecg, hidden_dim=hidden),
            "tho": LSTMEncoder(dim_tho, hidden_dim=hidden),
        })

        # Invariance encoders (separate towers)
        self.inv = nn.ModuleDict({
            "abd": LSTMEncoder(dim_abd, hidden_dim=hidden),
            "acc": LSTMEncoder(dim_acc, hidden_dim=hidden),
            "ecg": LSTMEncoder(dim_ecg, hidden_dim=hidden),
            "tho": LSTMEncoder(dim_tho, hidden_dim=hidden),
        })

        
        self.proj = nn.ModuleDict({
            m: ProjectionHead(hidden, hidden=128, out_dim=128) for m in self.modalities
        })

        # CIF imagination module: predicts one modality's feature (H=hidden)
        feat_dim_all = hidden * len(self.modalities)
        self.cif_im = ImaginationModule(feat_dim=hidden, inv_dim=feat_dim_all, num_stages=5)

        # Classifier over concatenated modality features
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim_all, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes)
        )

    
    def _encode_modalities(self, x_dict):
        """Return dict of per-modality features h_m (B, H)"""
        return {m: self.enc[m](x_dict[m]) for m in self.modalities}

    def _encode_invariances(self, x_dict):
        """Return dict of per-modality invariances H_m (B, H)"""
        return {m: self.inv[m](x_dict[m]) for m in self.modalities}

    def _concat_ordered(self, h_dict):
        """Concatenate in fixed modality order"""
        return torch.cat([h_dict[m] for m in self.modalities], dim=1)

    def forward(self, x_abd, x_acc, x_ecg, x_tho, missing_mask=None):
        """
        missing_mask: dict like {'abd': True/False, ...}. Supports at most ONE missing at a time in this forward.
        Returns:
          dict(logits, h_prime, H_prime, h_dict, H_dict, imagined={name: pred})
        """
        x_dict = {"abd": x_abd, "acc": x_acc, "ecg": x_ecg, "tho": x_tho}
        missing = None
        if missing_mask:
            for m in self.modalities:
                if missing_mask.get(m, False):
                    x_dict[m] = torch.zeros_like(x_dict[m])
                    missing = m
                    break  # handle one missing per forward

        # Encode modality + invariance towers
        h_dict = self._encode_modalities(x_dict)         # per-modality features
        H_dict = self._encode_invariances(x_dict)        # per-modality invariances
        h_prime = self._concat_ordered(h_dict)           # (B, 4H)
        H_prime = self._concat_ordered(H_dict)           # (B, 4H)

        imagined = {}
        if missing is not None:
            # Fuse available features to condition imagination
            others = [m for m in self.modalities if m != missing]
            # Sum the available modality features as a simple fusion (you can swap for a learned fusion)
            h_other = torch.stack([h_dict[m] for m in others], dim=0).sum(dim=0)  # (B, H)

            # Predict the missing modality feature vector
            h_pred = self.cif_im(h_other, H_prime)  # (B, H)  <-- ensure ImaginationModule returns (B, H)
            imagined[missing] = h_pred

            # Replace the missing slice inside h_prime
            # Build new ordered list with the predicted feature in the right place
            h_list = []
            for m in self.modalities:
                if m == missing:
                    h_list.append(h_pred)
                else:
                    h_list.append(h_dict[m])
            h_prime = torch.cat(h_list, dim=1)

        logits = self.classifier(h_prime)
        return dict(
            logits=logits,
            h_prime=h_prime,
            H_prime=H_prime,
            h_dict=h_dict,
            H_dict=H_dict,
            imagined=imagined,
        )




def pretrain_cif_4mod(model, loader, device, epochs=5, lr=2e-4, omega=0.5, temperature=0.5):
    """
    Supervised classification + average pairwise NT-Xent between all invariance projections.
    """
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    ce_loss = nn.CrossEntropyLoss()

    for ep in range(epochs):
        model.train()
        running = 0.0
        for batch in loader:
            xb_abd, xb_acc, xb_ecg, xb_tho, yb = batch
            xb_abd, xb_acc, xb_ecg, xb_tho, yb = xb_abd.to(device), xb_acc.to(device), xb_ecg.to(device), xb_tho.to(device), yb.to(device)

            out = model(xb_abd, xb_acc, xb_ecg, xb_tho, missing_mask=None)
            logits = out["logits"]

            # classification
            loss_cls = ce_loss(logits, yb)

            # invariance contrastive across all pairs
            H_dict = model._encode_invariances({"abd": xb_abd, "acc": xb_acc, "ecg": xb_ecg, "tho": xb_tho})
            Z_list = [model.proj[m](H_dict[m]) for m in model.modalities]  # list of (B, D)
            loss_cl = average_pairwise_contrastive(Z_list, temperature=temperature)

            loss = loss_cls + omega * loss_cl
            optim.zero_grad()
            loss.backward()
            optim.step()
            running += loss.item()

        print(f"[Pretrain CIF 4Mod] Epoch {ep+1}/{epochs} Loss: {running/len(loader):.4f}")


def train_cif_mmin_4mod(model, loader, device, epochs=5, lr=2e-4, lambda1=1.0, lambda2=100.0, missing_strategy="random"):
    """
    CIF-MMIN stage:
      - Freeze a deep-copied teacher (locked_model) for stable targets.
      - Simulate ONE missing modality per batch (random or round-robin).
      - Loss = CE + lambda1 * invariance alignment + lambda2 * imagination loss (for the missing modality).
    """
    locked_model = deepcopy(model).to(device)
    for p in locked_model.parameters():
        p.requires_grad = False

    optim = torch.optim.Adam(model.parameters(), lr=lr)
    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()

    mods = model.modalities
    rr_idx = 0  # for round-robin if needed

    for ep in range(epochs):
        model.train()
        running = 0.0

        for batch in loader:
            xb_abd, xb_acc, xb_ecg, xb_tho, yb = batch
            xb_abd, xb_acc, xb_ecg, xb_tho, yb = xb_abd.to(device), xb_acc.to(device), xb_ecg.to(device), xb_tho.to(device), yb.to(device)

            # choose missing modality for this batch
            if missing_strategy == "random":
                missing = random.choice(mods)
            else:  # round-robin
                missing = mods[rr_idx % len(mods)]
                rr_idx += 1

            missing_mask = {m: (m == missing) for m in mods}

            # student forward with simulated missing
            out = model(xb_abd, xb_acc, xb_ecg, xb_tho, missing_mask=missing_mask)
            logits, H_prime, imagined = out["logits"], out["H_prime"], out["imagined"]

            # teacher (locked) full encodings for targets
            with torch.no_grad():
                # modality encoder targets (ground truth features)
                h_full_dict = locked_model._encode_modalities({
                    "abd": xb_abd, "acc": xb_acc, "ecg": xb_ecg, "tho": xb_tho
                })
                # invariance encoder targets
                H_full = locked_model._concat_ordered(
                    locked_model._encode_invariances({
                        "abd": xb_abd, "acc": xb_acc, "ecg": xb_ecg, "tho": xb_tho
                    })
                )
                # target for missing modality imagination
                h_miss_gt = h_full_dict[missing]  # (B, H)

            # Losses
            loss_cls = ce_loss(logits, yb)
            loss_inv = torch.sqrt(mse_loss(H_full, H_prime) + 1e-8)

            # Imagination loss (compare imagined vector for the missing modality vs target)
            if missing not in imagined:
                raise RuntimeError("Expected imagined vector for missing modality, but none was returned.")
            h_pred = imagined[missing]
            loss_img = torch.sqrt(mse_loss(h_miss_gt, h_pred) + 1e-8)

            loss = loss_cls + lambda1 * loss_inv + lambda2 * loss_img

            optim.zero_grad()
            loss.backward()
            optim.step()

            running += loss.item()

        print(f"[CIF-MMIN 4Mod] Epoch {ep+1}/{epochs} Loss: {running/len(loader):.4f}")


if __name__ == "__main__":
    set_seed(60)

    # Load features: each assumed shape (N, F) or (N, T, F)
    abd = np.load('refined_features_abd_new.npy')
    acc = np.load('refined_features_acc_new.npy')
    ecg = np.load('refined_features_ecg_new.npy')
    tho = np.load('refined_features_tho_new.npy')
    labels = np.load('class_labels_new.npy')

    abd_t = torch.tensor(abd, dtype=torch.float32)
    acc_t = torch.tensor(acc, dtype=torch.float32)
    ecg_t = torch.tensor(ecg, dtype=torch.float32)
    tho_t = torch.tensor(tho, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.long)
    print("ABD:", abd_t.shape)
    print("ACC:", acc_t.shape)
    print("ECG:", ecg_t.shape)
    print("THO:", tho_t.shape)
    print("Labels:", labels_t.shape)

    min_len = min(abd_t.size(0), acc_t.size(0), ecg_t.size(0), tho_t.size(0), labels_t.size(0))

    abd_t    = abd_t[:min_len]
    acc_t    = acc_t[:min_len]
    ecg_t    = ecg_t[:min_len]
    tho_t    = tho_t[:min_len]
    labels_t = labels_t[:min_len]


    dataset = TensorDataset(abd_t, acc_t, ecg_t, tho_t, labels_t)

    # Split
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_ds, test_ds = random_split(dataset, [train_size, test_size])
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = CIF_MMIN_4Mod(
        dim_abd=abd_t.shape[-1],
        dim_acc=acc_t.shape[-1],
        dim_ecg=ecg_t.shape[-1],
        dim_tho=tho_t.shape[-1],
        hidden=128,
        num_classes=len(torch.unique(labels_t))
    ).to(device)

    # -------- Pretrain CIF (classification + multi-pair contrastive) --------
    pretrain_cif_4mod(model, train_loader, device, epochs=50, lr=2e-4, omega=0.5, temperature=0.5)


    # -------- CIF-MMIN phase (simulate ONE missing modality per batch) ------
    train_cif_mmin_4mod(model, train_loader, device, epochs=50, lr=2e-4, lambda1=1.0, lambda2=100.0, missing_strategy="random")

    # Model summary (use a tiny batch slice)
    summary(model,
            input_data=(abd_t[:2].to(device), acc_t[:2].to(device), ecg_t[:2].to(device), tho_t[:2].to(device)),
            col_names=["input_size", "output_size", "num_params"])

    save_path = "cif_mmin_4mod_model.pkl"
    torch.save(model, save_path)
    print(f"Model saved to {save_path}")

    

   



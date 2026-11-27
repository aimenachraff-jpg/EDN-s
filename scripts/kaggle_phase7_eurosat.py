# Phase 7 + EDSR downstream evaluation on Kaggle (self-contained).
# Dataset source: apollo2506/eurosat-dataset (EuroSAT MS, 13 bands, 64x64)
# Output: /kaggle/working/phase7_eurosat.json
import os, sys, json, time, csv, math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import rasterio
from pathlib import Path

# ---------------- config ----------------
DATA_ROOT = "/kaggle/input"
OUT = "/kaggle/working/phase7_eurosat.json"
EPOCHS_CLS = 12
EPOCHS_SR = 15
BATCH = 128
SR_BATCH = 16
SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, flush=True)

EUROSAT_CLASSES = ["AnnualCrop","Forest","HerbaceousVegetation","Highway","Industrial","Pasture","PermanentCrop","Residential","River","SeaLake"]
SEL_BANDS = (1,2,3,7)  # B2,B3,B4,B8 (0-based into 13)

# ---------------- dataset ----------------
def scan(root):
    items = []
    name_to_label = {c.lower(): i for i, c in enumerate(EUROSAT_CLASSES)}
    for dirpath, _, files in os.walk(root):
        parent = os.path.basename(dirpath).lower()
        if parent not in name_to_label: continue
        li = name_to_label[parent]
        for f in files:
            if f.endswith(".tif"):
                items.append((os.path.join(dirpath, f), li))
    items.sort(key=lambda z: z[0])
    return items

def stratified_split(items, seed=42, fr=(0.7,0.15,0.15)):
    rng = np.random.default_rng(seed)
    by = {}
    for it in items: by.setdefault(it[1], []).append(it)
    tr, va, te = [], [], []
    for lab in sorted(by):
        arr = list(by[lab]); rng.shuffle(arr)
        n = len(arr); ntr = int(round(n*fr[0])); nva = int(round(n*fr[1]))
        ntr = max(1, min(ntr, n-2)); nva = max(1, min(nva, n-ntr-1))
        tr += arr[:ntr]; va += arr[ntr:ntr+nva]; te += arr[ntr+nva:]
    for x in (tr, va, te): x.sort(key=lambda z: z[0])
    return tr, va, te

def read_patch(path):
    with rasterio.open(path) as src:
        arr = src.read(indexes=[i+1 for i in SEL_BANDS]).astype("float32")
    arr = np.clip(arr / 10000.0, 0.0, 1.0)
    return arr

class EuroSAT(Dataset):
    def __init__(self, samples, mean=None, std=None, augment=False, normalize=True, seed=42):
        self.samples = list(samples); self.mean = np.zeros(4,dtype="float32") if mean is None else np.asarray(mean,dtype="float32")
        self.std = np.ones(4,dtype="float32") if std is None else np.asarray(std,dtype="float32")
        self.augment = augment; self.normalize = normalize; self.rng = np.random.default_rng(seed)
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        path, lab = self.samples[i]
        arr = read_patch(path)
        if self.augment:
            if self.rng.random() < 0.5: arr = arr[:,:,::-1]
            if self.rng.random() < 0.5: arr = arr[:,::-1,:]
            if self.rng.random() < 0.5: arr = np.rot90(arr, k=int(self.rng.integers(1,4)), axes=(1,2))
            arr = np.ascontiguousarray(arr)
        if self.normalize:
            arr = (arr - self.mean[:,None,None]) / (self.std[:,None,None] + 1e-8)
        return torch.from_numpy(arr), int(lab)

# ---------------- models ----------------
class SmallCNN(nn.Module):
    def __init__(self, in_ch=4, num_classes=10, dropout=0.3):
        super().__init__()
        def block(ic, oc):
            return nn.Sequential(nn.Conv2d(ic,oc,3,padding=1,bias=False), nn.BatchNorm2d(oc), nn.ReLU(True),
                                 nn.Conv2d(oc,oc,3,padding=1,bias=False), nn.BatchNorm2d(oc), nn.ReLU(True))
        self.features = nn.Sequential(block(in_ch,32), nn.MaxPool2d(2), block(32,64), nn.MaxPool2d(2),
                                      block(64,128), nn.MaxPool2d(2), block(128,256), nn.MaxPool2d(2))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, num_classes))
    def forward(self, x): return self.head(self.features(x))

class ResBlock(nn.Module):
    def __init__(self, n_feats, res_scale=1.0):
        super().__init__(); self.res_scale=res_scale
        self.body = nn.Sequential(nn.Conv2d(n_feats,n_feats,3,padding=1), nn.ReLU(True), nn.Conv2d(n_feats,n_feats,3,padding=1))
    def forward(self, x): return x + self.body(x)*self.res_scale

class Upsampler(nn.Sequential):
    def __init__(self, scale, n_feats):
        m=[]
        if (scale & (scale-1))==0:
            for _ in range(int(scale.bit_length()-1)):
                m += [nn.Conv2d(n_feats,4*n_feats,3,padding=1), nn.PixelShuffle(2)]
        super().__init__(*m)

class EDSR(nn.Module):
    def __init__(self, n_resblocks=16, n_feats=64, scale=4, in_ch=4, out_ch=4, res_scale=1.0):
        super().__init__()
        self.scale=scale
        self.head = nn.Conv2d(in_ch, n_feats, 3, padding=1)
        body = [ResBlock(n_feats, res_scale=res_scale) for _ in range(n_resblocks)] + [nn.Conv2d(n_feats,n_feats,3,padding=1)]
        self.body = nn.Sequential(*body)
        self.upsample = Upsampler(scale, n_feats)
        self.tail = nn.Conv2d(n_feats, out_ch, 3, padding=1)
        self.sub_mean = nn.Conv2d(in_ch, in_ch, 1); self.add_mean = nn.Conv2d(out_ch, out_ch, 1)
        nn.init.eye_(self.sub_mean.weight.view(in_ch,in_ch)); nn.init.zeros_(self.sub_mean.bias)
        nn.init.eye_(self.add_mean.weight.view(out_ch,out_ch)); nn.init.zeros_(self.add_mean.bias)
    def forward(self, x):
        x = self.sub_mean(x); x0 = self.head(x); res = self.body(x0); res = res + x0
        x = self.upsample(res); x = self.tail(x); x = self.add_mean(x); return x

# ---------------- degradation (Wald) ----------------
def degrade(hr):
    # hr: [4,64,64] float [0,1] -> lr [4,16,16]
    import cv2
    out = np.zeros((4,16,16), dtype="float32")
    for c in range(4):
        # gaussian blur sigma ~0.35*scale
        k = 5
        blur = cv2.GaussianBlur(hr[c], (k,k), 0.35*4/2.0 if False else 1.4)
        out[c] = cv2.resize(blur, (16,16), interpolation=cv2.INTER_AREA)
    # poisson-gaussian noise SNR 20dB approx
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, out.shape).astype("float32")
    out = np.clip(out + noise, 0, 1)
    # 10-bit quantization
    out = np.round(out * 1023) / 1023.0
    return out.astype("float32")

# ---------------- data ----------------
items = scan(DATA_ROOT)
print("patches:", len(items), flush=True)
tr, va, te = stratified_split(items)
# normalization stats (compute on train subset, channel-wise)
sample_means = np.zeros(4); sample_stds = np.zeros(4); n=0
for path,_ in tr[:2000]:
    a = read_patch(path); sample_means += a.reshape(4,-1).mean(1); sample_stds += a.reshape(4,-1).std(1); n+=1
mean = sample_means/n; std = sample_stds/n
std = np.clip(std, 1e-3, None)
mean = mean.astype("float32"); std = std.astype("float32")
print("mean", mean, "std", std, flush=True)

train_loader = DataLoader(EuroSAT(tr, mean, std, augment=True, normalize=True), batch_size=BATCH, shuffle=True, num_workers=2)
val_loader = DataLoader(EuroSAT(va, mean, std, normalize=True), batch_size=BATCH, shuffle=False, num_workers=2)
test_loader = DataLoader(EuroSAT(te, mean, std, normalize=False), batch_size=BATCH, shuffle=False, num_workers=2)
print("train/val/test:", len(tr), len(va), len(te), flush=True)

# ---------------- train classifier ----------------
cls = SmallCNN().to(device)
opt = torch.optim.AdamW(cls.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_CLS)
crit = nn.CrossEntropyLoss()
best_acc = -1; best_state=None
for ep in range(1, EPOCHS_CLS+1):
    cls.train(); rl=0; seen=0
    for x,y in train_loader:
        x,y = x.to(device), y.to(device)
        opt.zero_grad(); out=cls(x); loss=crit(out,y); loss.backward(); opt.step()
        rl += loss.item()*x.size(0); seen+=x.size(0)
    sched.step()
    cls.eval(); correct=0; tot=0
    with torch.no_grad():
        for x,y in val_loader:
            x,y=x.to(device),y.to(device); correct += (cls(x).argmax(1)==y).sum().item(); tot+=y.size(0)
    acc = correct/tot
    print(f"cls epoch {ep}/{EPOCHS_CLS} loss={rl/seen:.4f} val_acc={acc:.4f}", flush=True)
    if acc>best_acc: best_acc=acc; best_state={k:v.cpu().clone() for k,v in cls.state_dict().items()}
cls.load_state_dict(best_state); cls.eval()
print("best val acc:", best_acc, flush=True)

# ---------------- train EDSR ----------------
def make_sr_pairs(samples, n=4000):
    # build HR/LR pairs for EDSR training on EuroSAT patches
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(samples), size=min(n,len(samples)), replace=False)
    hrs=[]; lrs=[]
    for i in idx:
        hr = read_patch(samples[i][0])  # [4,64,64] [0,1]
        lr = degrade(hr)  # [4,16,16]
        hrs.append(hr); lrs.append(lr)
    return np.stack(hrs), np.stack(lrs)

hrs, lrs = make_sr_pairs(tr, n=4000)
print("sr pairs:", hrs.shape, lrs.shape, flush=True)
# normalize
hrs_n = (hrs - mean[:,None,None])/(std[:,None,None]+1e-8)
lrs_n = (lrs - mean[:,None,None])/(std[:,None,None]+1e-8)
hrs_n = hrs_n.astype("float32"); lrs_n = lrs_n.astype("float32")

edsr = EDSR().to(device)
opt2 = torch.optim.Adam(edsr.parameters(), lr=2e-4)
crit2 = nn.L1Loss()
for ep in range(1, EPOCHS_SR+1):
    edsr.train(); rl=0; seen=0
    perm = np.random.permutation(len(hrs_n))
    for i in range(0, len(hrs_n), SR_BATCH):
        bi = perm[i:i+SR_BATCH]
        x = torch.from_numpy(lrs_n[bi]).to(device)
        y = torch.from_numpy(hrs_n[bi]).to(device)
        opt2.zero_grad(); out=edsr(x); loss=crit2(out,y); loss.backward(); opt2.step()
        rl += loss.item()*x.size(0); seen+=x.size(0)
    print(f"edsr epoch {ep}/{EPOCHS_SR} loss={rl/seen:.4f}", flush=True)
edsr.eval()

# ---------------- eval ----------------
def predict(model, arr_norm):
    with torch.no_grad():
        return model(torch.from_numpy(arr_norm).to(device)).argmax(1).cpu().numpy()

# HR preds
hr_preds=[]; labels_all=[]
mean_t = torch.from_numpy(mean).view(1,4,1,1).to(device)
std_t = torch.from_numpy(std).view(1,4,1,1).to(device)
for x,y in test_loader:
    x = x.to(device)
    hr_norm = (x - mean_t) / std_t
    hr_preds.append(cls(hr_norm).argmax(1).cpu().numpy()); labels_all.append(y.numpy())
hr_preds=np.concatenate(hr_preds); labels_all=np.concatenate(labels_all)
hr_acc = float((hr_preds==labels_all).mean())

# bicubic
bic_preds=[]
for x,y in test_loader:
    # x here is raw? test_loader normalize=False -> raw [0,1]; but dataset returns normalized if normalize=True. We set normalize=False, so x is raw.
    pass
# Re-run bicubic eval manually on raw patches
bic_preds_list=[]
for path,lab in te:
    hr = read_patch(path)
    lr = degrade(hr)
    import cv2
    sr = np.zeros((4,64,64),dtype="float32")
    for c in range(4):
        sr[c] = cv2.resize(lr[c], (64,64), interpolation=cv2.INTER_CUBIC)
    sr = np.clip(sr,0,1)
    sr_n = (sr - mean[:,None,None])/(std[:,None,None]+1e-8)
    with torch.no_grad():
        p = cls(torch.from_numpy(sr_n).unsqueeze(0).to(device)).argmax(1).item()
    bic_preds_list.append(p)
bic_preds = np.array(bic_preds_list)
bic_acc = float((bic_preds==labels_all).mean())

# edsr
edsr_preds_list=[]
for path,lab in te:
    hr = read_patch(path)
    lr = degrade(hr)
    lr_n = (lr - mean[:,None,None])/(std[:,None,None]+1e-8)
    with torch.no_grad():
        sr_n = edsr(torch.from_numpy(lr_n).unsqueeze(0).to(device)).cpu().numpy()[0]
    sr_n = np.clip(sr_n, -5, 5)
    # convert normalized sr back to classifier input (already normalized) -> feed directly
    with torch.no_grad():
        p = cls(torch.from_numpy(sr_n).unsqueeze(0).to(device)).argmax(1).item()
    edsr_preds_list.append(p)
edsr_preds = np.array(edsr_preds_list)
edsr_acc = float((edsr_preds==labels_all).mean())

def semantic(hr_p, sr_p, labels, thr=0.15):
    hc = (hr_p==labels); sc = (sr_p==labels)
    ha = hc.mean(); sa = sc.mean()
    rel = (ha-sa)/max(ha,1e-8)
    hall = ((~sc)&hc).mean()
    return {"hr_acc":float(ha),"sr_acc":float(sa),"relative_drop":float(rel),"semantic_hallucination_rate":float(hall),"detected":bool(rel>thr)}

results = {
  "device": device,
  "n_test": int(len(te)),
  "hr_accuracy": hr_acc,
  "bicubic": {"accuracy": bic_acc, "semantic": semantic(hr_preds, bic_preds, labels_all)},
  "edsr": {"accuracy": edsr_acc, "semantic": semantic(hr_preds, edsr_preds, labels_all)},
  "classifier_val_acc": float(best_acc),
}
# save
with open(OUT, "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2), flush=True)
print("SAVED", OUT, flush=True)

from pathlib import Path
import re
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torch.nn import functional as F

EXTENSIONS = {'.png', '.tif', '.tiff', '.bmp', '.jpg', '.jpeg'}

def image_files(root):
    root = Path(root)
    return sorted(p for p in root.rglob('*') if p.suffix.lower() in EXTENSIONS)

def load_gray(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('F'), dtype=np.float32)

def degradation_tag(path):
    name = Path(path).stem.lower()
    tags = []
    if 'speckle' in name: tags.append('speckle')
    if 'gaussian' in name or 'gauss' in name: tags.append('gaussian')
    tags += re.findall(r'(?<!\d)x([124])(?!\d)', name)
    return '+'.join(tags) if tags else 'unspecified'

def paired_paths(degraded_root, target_root):
    droot, troot = Path(degraded_root), Path(target_root)
    targets = image_files(troot)
    by_relative = {p.relative_to(troot).with_suffix(''): p for p in targets}
    by_stem = {}
    for p in targets: by_stem.setdefault(p.stem, []).append(p)
    pairs, missing = [], []
    for d in image_files(droot):
        key = d.relative_to(droot).with_suffix('')
        t = by_relative.get(key)
        if t is None and len(by_stem.get(d.stem, [])) == 1: t = by_stem[d.stem][0]
        if t is None: missing.append(str(d))
        else: pairs.append((d,t))
    if missing:
        print(f'Warning: skipped {len(missing)} degraded files without an unambiguous target.')
    if not pairs: raise ValueError('No image pairs found. Check the two dataset roots and names.')
    return pairs

def normalize_pair(degraded, target, low=0.1, high=99.9):
    lo = min(np.percentile(degraded, low), np.percentile(target, low))
    hi = max(np.percentile(degraded, high), np.percentile(target, high))
    scale = max(float(hi-lo), 1e-6)
    return (degraded-lo)/scale, np.clip((target-lo)/scale, 0, 1), float(lo), scale

class PairedRestorationDataset(Dataset):
    def __init__(self, degraded_root, target_root, patch_size=None, training=False, low=0.1, high=99.9):
        self.droot, self.pairs = Path(degraded_root), paired_paths(degraded_root, target_root)
        self.patch_size, self.training, self.low, self.high = patch_size, training, low, high
    def __len__(self): return len(self.pairs)
    def __getitem__(self, index):
        dp, tp = self.pairs[index]; d, t = load_gray(dp), load_gray(tp)
        dh,dw = d.shape; th,tw = t.shape
        if th < dh or tw < dw: raise ValueError(f'Target smaller than degraded: {dp}')
        # Paired target-space random crop; LR crop is selected with the same coordinates.
        if self.training and self.patch_size:
            ps = self.patch_size
            if min(th,tw) >= ps:
                y=np.random.randint(0, th-ps+1); x=np.random.randint(0, tw-ps+1)
                sy,sx = dh/th, dw/tw; dy0,dy1=int(y*sy), max(int((y+ps)*sy), int(y*sy)+1); dx0,dx1=int(x*sx), max(int((x+ps)*sx), int(x*sx)+1)
                d, t = d[dy0:dy1,dx0:dx1], t[y:y+ps,x:x+ps]
            else:
                # Keep batches rectangular when small dies coexist with larger ones.
                t = F.interpolate(torch.from_numpy(t)[None,None], size=(ps,ps), mode='bicubic', align_corners=False)[0,0].numpy()
        d,t,lo,scale = normalize_pair(d,t,self.low,self.high)
        # Make collated training batches valid even when they mix 1×/2×/4× pairs.
        # This is the same bicubic baseline used by the residual model at inference.
        if d.shape != t.shape:
            d = F.interpolate(torch.from_numpy(d)[None,None], size=t.shape, mode='bicubic', align_corners=False)[0,0].numpy()
        return {'degraded':torch.from_numpy(d)[None], 'target':torch.from_numpy(t)[None], 'path':str(dp.relative_to(self.droot)), 'tag':degradation_tag(dp), 'offset':lo, 'range':scale}

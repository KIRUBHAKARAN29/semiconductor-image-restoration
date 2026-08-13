"""Restore a directory of grayscale images, optionally measuring paired PSNR/SSIM."""
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from tqdm import tqdm
from data import image_files, load_gray, paired_paths, normalize_pair
from metrics import psnr_ssim
from models import ResidualUNet

def save_png(array,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    # PNG export is deliberately visual/portable; preserve the robust input scale rather than silently clipping noise.
    lo,hi=np.percentile(array,.1),np.percentile(array,99.9); u8=np.clip((array-lo)/max(hi-lo,1e-6)*255,0,255).astype(np.uint8)
    Image.fromarray(u8,mode='L').save(path)

def main():
    ap=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--checkpoint',required=True); ap.add_argument('--test-dir',required=True); ap.add_argument('--output-dir',required=True); ap.add_argument('--ground-truth-dir'); ap.add_argument('--scale',type=int,choices=(1,2,4),default=1); ap.add_argument('--device',default='auto'); ap.add_argument('--percentile-low',type=float,default=.1); ap.add_argument('--percentile-high',type=float,default=99.9)
    a=ap.parse_args(); dev=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else ('cpu' if a.device=='auto' else a.device)); ckpt=torch.load(a.checkpoint,map_location=dev,weights_only=False); model=ResidualUNet(ckpt.get('config',{}).get('base_channels',32)).to(dev); model.load_state_dict(ckpt['model']); model.eval()
    root,out=Path(a.test_dir),Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    pairs = paired_paths(root,a.ground_truth_dir) if a.ground_truth_dir else [(p,None) for p in image_files(root)]
    if not pairs: raise ValueError('No supported images found in --test-dir')
    rows=[]
    with torch.no_grad():
      for dp,tp in tqdm(pairs,desc='restoring'):
        d=load_gray(dp)
        if tp:
            target=load_gray(tp); dn,tn,offset,rng=normalize_pair(d,target,a.percentile_low,a.percentile_high); output_size=target.shape
        else:
            offset=float(np.percentile(d,a.percentile_low)); rng=max(float(np.percentile(d,a.percentile_high)-offset),1e-6); dn=(d-offset)/rng; tn=None; output_size=(d.shape[0]*a.scale,d.shape[1]*a.scale)
        pred=model(torch.from_numpy(dn)[None,None].to(dev),output_size).clamp(0,1)[0,0].cpu().numpy(); rel=dp.relative_to(root).with_suffix('.png'); save_png(pred*rng+offset,out/rel)
        if tn is not None:
            psnr,ssim=psnr_ssim(pred,tn); rows.append({'image':str(rel),'psnr':psnr,'ssim':ssim})
    if rows:
        summary={'mean_psnr':float(np.mean([x['psnr'] for x in rows])),'mean_ssim':float(np.mean([x['ssim'] for x in rows])),'images':rows}; (out/'metrics.json').write_text(json.dumps(summary,indent=2)); print(json.dumps({k:v for k,v in summary.items() if k!='images'},indent=2))
    else: print(f'Restored {len(pairs)} images to {out}; no ground truth supplied, so metrics were skipped.')
if __name__ == '__main__': main()

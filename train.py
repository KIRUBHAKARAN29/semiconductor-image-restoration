"""Train a paired grayscale semiconductor-image restoration model."""
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml
from tqdm import tqdm
from data import PairedRestorationDataset
from metrics import restoration_loss, psnr_ssim
from models import ResidualUNet

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    try: torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception: pass

def seed_worker(worker_id):
    # DataLoader workers need their own deterministic NumPy stream on Windows too.
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def device_from(value): return torch.device('cuda' if value == 'auto' and torch.cuda.is_available() else ('cpu' if value == 'auto' else value))

@torch.no_grad()
def validate(model, dataset, device):
    model.eval(); rows=[]
    for sample in tqdm(dataset, desc='validating', leave=False):
        d=sample['degraded'].unsqueeze(0).to(device); t=sample['target'].unsqueeze(0).to(device)
        p=model(d, t.shape[-2:]).clamp(0,1)[0,0].cpu().numpy()
        psnr,ssim=psnr_ssim(p, t[0,0].cpu().numpy()); rows.append((psnr,ssim))
    return {'psnr':float(np.mean([r[0] for r in rows])), 'ssim':float(np.mean([r[1] for r in rows]))}

def main():
    ap=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--config', default='configs/default.yaml'); ap.add_argument('--train-degraded', required=True); ap.add_argument('--train-target', required=True)
    ap.add_argument('--val-degraded', required=True); ap.add_argument('--val-target', required=True); ap.add_argument('--output-dir', required=True); ap.add_argument('--resume')
    ap.add_argument('--epochs', type=int); ap.add_argument('--batch-size', type=int); ap.add_argument('--learning-rate', type=float); ap.add_argument('--device')
    args=ap.parse_args(); cfg=yaml.safe_load(Path(args.config).read_text()) or {}
    for key in ('epochs','batch_size','learning_rate','device'):
        value=getattr(args,key)
        if value is not None: cfg[key]=value
    seed_everything(int(cfg.get('seed',1337))); device=device_from(cfg.get('device','auto')); out=Path(args.output_dir); (out/'checkpoints').mkdir(parents=True,exist_ok=True)
    (out/'config_used.yaml').write_text(yaml.safe_dump(cfg,sort_keys=True))
    low,high=cfg.get('percentile_low',.1),cfg.get('percentile_high',99.9)
    train_ds=PairedRestorationDataset(args.train_degraded,args.train_target,cfg.get('patch_size',256),True,low,high)
    val_ds=PairedRestorationDataset(args.val_degraded,args.val_target,None,False,low,high)
    generator=torch.Generator(); generator.manual_seed(int(cfg.get('seed',1337)))
    loader=DataLoader(train_ds,batch_size=cfg.get('batch_size',4),shuffle=True,num_workers=cfg.get('num_workers',2),pin_memory=device.type=='cuda',worker_init_fn=seed_worker,generator=generator)
    model=ResidualUNet(cfg.get('base_channels',32)).to(device); opt=torch.optim.AdamW(model.parameters(),lr=cfg.get('learning_rate',2e-4),weight_decay=cfg.get('weight_decay',1e-5)); scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg.get('epochs',100))
    start,best=1,-float('inf')
    if args.resume:
        ckpt=torch.load(args.resume,map_location=device,weights_only=False); model.load_state_dict(ckpt['model']); opt.load_state_dict(ckpt['optimizer']); start=ckpt['epoch']+1; best=ckpt.get('best_psnr',best)
    history=[]
    for epoch in range(start,cfg.get('epochs',100)+1):
        model.train(); losses=[]
        for batch in tqdm(loader,desc=f'epoch {epoch}/{cfg["epochs"]}'):
            d,t=batch['degraded'].to(device),batch['target'].to(device); opt.zero_grad(set_to_none=True); loss=restoration_loss(model(d,t.shape[-2:]),t); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); losses.append(loss.item())
        scheduler.step(); val=validate(model,val_ds,device); record={'epoch':epoch,'train_loss':float(np.mean(losses)),**val}; history.append(record); print(json.dumps(record))
        state={'epoch':epoch,'model':model.state_dict(),'optimizer':opt.state_dict(),'config':cfg,'best_psnr':max(best,val['psnr'])}
        torch.save(state,out/'checkpoints'/'last.pt')
        if val['psnr']>best: best=val['psnr']; torch.save(state,out/'checkpoints'/'best.pt')
        if epoch % int(cfg.get('save_every',10))==0: torch.save(state,out/'checkpoints'/f'epoch_{epoch:03d}.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2))
if __name__ == '__main__': main()

import torch
from torch.nn import functional as F
from skimage.metrics import structural_similarity
import numpy as np

def ssim_torch(x, y, window=11):
    c1, c2 = 0.01**2, 0.03**2
    mu_x=F.avg_pool2d(x,window,1,window//2); mu_y=F.avg_pool2d(y,window,1,window//2)
    sx=F.avg_pool2d(x*x,window,1,window//2)-mu_x*mu_x; sy=F.avg_pool2d(y*y,window,1,window//2)-mu_y*mu_y; sxy=F.avg_pool2d(x*y,window,1,window//2)-mu_x*mu_y
    return (((2*mu_x*mu_y+c1)*(2*sxy+c2))/((mu_x**2+mu_y**2+c1)*(sx+sy+c2))).mean()

def edge_loss(x,y):
    kx=torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]],device=x.device,dtype=x.dtype).view(1,1,3,3); ky=kx.transpose(2,3)
    return (F.l1_loss(F.conv2d(x,kx,padding=1),F.conv2d(y,kx,padding=1))+F.l1_loss(F.conv2d(x,ky,padding=1),F.conv2d(y,ky,padding=1)))

def restoration_loss(pred,target):
    charbonnier=torch.sqrt((pred-target).pow(2)+1e-6).mean()
    return charbonnier + .15*(1-ssim_torch(pred,target)) + .05*edge_loss(pred,target)

def psnr_ssim(pred, target):
    p=np.clip(pred,0,1).astype(np.float32); t=np.clip(target,0,1).astype(np.float32)
    mse=float(np.mean((p-t)**2)); psnr=99.0 if mse == 0 else float(10*np.log10(1/mse))
    size=min(t.shape); ssim=float(structural_similarity(t,p,data_range=1.0,win_size=min(7, size if size%2 else size-1))) if size >= 3 else float('nan')
    return psnr,ssim

"""Task-preserving alignment helpers; development uses validation only."""
import math
import torch
from torch import nn
from torch.nn import functional as F
def projected_loss(a,b,groups,metadata,temperature=.07):
    scores=F.normalize(a,dim=-1)@F.normalize(b,dim=-1).T/temperature
    positive=groups[:,None].eq(groups[None,:])
    # Conservatively exclude all same-protein and identical-peptide non-pairs.
    allowed=(metadata[:,0,None]!=metadata[None,:,0]) & (metadata[:,1,None]!=metadata[None,:,1])
    valid=allowed|positive
    masked=scores.masked_fill(~valid,-torch.inf)
    pos=scores.masked_fill(~positive,-torch.inf)
    return .5*sum((masked.logsumexp(d)-pos.logsumexp(d)).mean() for d in (0,1))
def schedule(step,total,steps_per_epoch,peak=.05,warmup_epochs=2):
    warmup=max(1,warmup_epochs*steps_per_epoch)
    if step<=warmup:return peak
    progress=min(1.,(step-warmup)/max(1,total-warmup))
    return peak*.5*(1+math.cos(math.pi*progress))
def projection(width):
    return nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,width))


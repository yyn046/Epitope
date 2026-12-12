"""Prediction consistency and joint objectives; Yang et al., Eqs. 7, 11-13."""
import math
import torch
from torch.nn import functional as F

def js_consistency(a,b):
    # Bernoulli distributions represented as softmax([0, logit]).
    logp=F.log_softmax(torch.stack((torch.zeros_like(a),a),-1),-1)
    logq=F.log_softmax(torch.stack((torch.zeros_like(b),b),-1),-1)
    logm=torch.logaddexp(logp,logq)-math.log(2.)
    return .5*((logp.exp()*(logp-logm)).sum(-1)+(logq.exp()*(logq-logm)).sum(-1)).mean()

def alignment_weight(mode,step,fixed=.1,steps_per_epoch=1,schedule_unit="step"):
    if mode=="none":return 0.
    if mode=="fixed":return fixed
    if step<1:raise ValueError("step starts at 1")
    t=float(step) if schedule_unit=="step" else 1.+(step-1)/steps_per_epoch
    return -math.expm1(-1./t)

def joint_objective(task,nce,js,kind,alpha):
    align={"none":task.new_zeros(()),"nce":nce,"js":js,"hybrid":nce+js}[kind]
    return (1.-alpha)*task+alpha*align


from pathlib import Path
import torch,sys
from utils.iwe import get_interpolation

if __name__ == "__main__":
    dev=sys.argv[1]
    torch.manual_seed(0)
    orig={}
    exec((Path(__file__).parent/'iwe_original.py').read_text(),orig)
    assert dev=='cpu' or torch.cuda.is_available()
    for count in (1000,10000) if dev=='cuda' else (100,1000):
        events=torch.rand(2,count,4)
        events[:,:,1:3]*=128
        flow=torch.randn(2,count,2)*0.03
        flow[:,0,:]=0
        events[:,0,1:3]=64
        for nearest in [False,True]:
            for t in [0,1]:
                def values(fn,device):
                    f=flow.to(device).detach().requires_grad_()
                    i,w=fn(events.to(device),f,t,(128,128),128,round_idx=nearest)
                    assert torch.isfinite(w).all() and w.shape[-1]==1
                    return [i.cpu(),w.detach().cpu()]+([] if nearest else [torch.autograd.grad(w.sum(),f)[0].cpu()])
                a=values(orig['get_interpolation'],'cpu')
                b=values(get_interpolation,dev)
                for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=0,atol=0)
    print('PASS',dev,'coordinates, interpolation weights, gradients',flush=True)

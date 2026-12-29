"""Real PyTorch example. Uses CPU or CUDA. No dataset downloads."""
import argparse
import time

import torch
from torch import nn
from neuralscope import TorchMonitor


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--no-open',action='store_true')
    cli.add_argument('--steps',type=int,default=800)
    cli.add_argument('--no-wait',action='store_true')
    cli.add_argument('--no-deltas',action='store_true')
    cli.add_argument('--summary',action='store_true')
    cli.add_argument('--nvidia',type=int,default=None)
    args=cli.parse_args()
    torch.manual_seed(42)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=nn.Sequential(nn.Linear(2,12),nn.ReLU(),nn.Linear(12,8),nn.ReLU(),nn.Linear(8,2)).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.004)
    with TorchMonitor(model,optimizer,every=2,name='PyTorch · Rings',deltas=not args.no_deltas,
                      graph_input=None if (args.summary or args.no_deltas) else [.4,-.7],nvidia=args.nvidia,auto_open=not args.no_open) as monitor:
        for i in range(args.steps):
            x=torch.rand(96,2,device=device)*2-1
            y=(x.square().sum(dim=-1)>.55).long()
            monitor.begin()
            optimizer.zero_grad(set_to_none=True)
            out=model(x)
            loss=nn.functional.cross_entropy(out,y)
            loss.backward()
            monitor.before_step()
            optimizer.step()
            monitor.end(loss,batch_size=len(x),acc=(out.argmax(-1)==y).float().mean()*100,
                        mean_logit=out.detach().abs().mean())
            time.sleep(.06)  # Only to make this tiny demo easier to inspect.
        if not args.no_wait:
            monitor.wait()


if __name__=='__main__':
    main()

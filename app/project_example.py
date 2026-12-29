"""An ordinary project with the researcher attached. No custom training loop required."""
import argparse
import time
import torch
from torch import nn
from research import ResearchMonitor

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--no-open',action='store_true')
    parser.add_argument('--stats-only',action='store_true')
    args=parser.parse_args()
    torch.manual_seed(7)
    torch.set_num_threads(1)
    model=nn.Sequential(nn.Conv2d(1,4,3),nn.BatchNorm2d(4),nn.ReLU(),
                        nn.MaxPool2d(2),nn.Flatten(),nn.Linear(36,12),
                        nn.GELU(),nn.Dropout(.15),nn.Linear(12,2))
    opt=torch.optim.AdamW(model.parameters(),lr=.004)
    with ResearchMonitor(model,opt,every=4,values=not args.stats_only,
                         auto_open=not args.no_open,name='Tiny vision') as monitor:
        for i in range(500):
            x=torch.rand(16,1,8,8)
            y=(x[:,:,:4].mean((1,2,3))>x[:,:,4:].mean((1,2,3))).long()
            opt.zero_grad(set_to_none=True)
            out=model(x)
            loss=nn.functional.cross_entropy(out,y)
            monitor.log(loss=loss,acc=(out.argmax(-1)==y).float().mean()*100)
            monitor.probe.tap('loss','CrossEntropy',scores=out,labels=y,loss=loss)
            loss.backward()
            opt.step()
            time.sleep(.10)
        monitor.wait()

if __name__=='__main__':
    main()

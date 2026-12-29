"""Two small CPU models with full, consecutive FP32 snapshots."""
import base64
import math
import time
import torch
from research import Probe
from torch import nn
import torch.nn.functional as F

WORDS = 'cat dog squirrel mouse jumps runs walks hops on tiles grass branches shelves'.split()
LABELS = ['Vertical','Horizontal','Diagonal','Cross']
LIMIT = 48
LR = .012


def rotate(x):
    # Interleaved rotary pairs. The four angular frequencies are 1, .1, .01, .001.
    phase = torch.arange(x.size(-2))[:,None] * (10000. ** (-torch.arange(4)/4))
    c,s = phase.cos(),phase.sin()
    a,b = x[...,::2], x[...,1::2]
    return torch.stack((a*c-b*s,a*s+b*c),dim=-1).flatten(-2)


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True)+1e-5)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv=nn.Linear(16,48,bias=False)
        self.out=nn.Linear(16,16,bias=False)
        self.up=nn.Linear(16,24,bias=False)
        self.down=nn.Linear(24,16,bias=False)

    def forward(self,x,intervention=None,use_rope=True):
        b,t,_=x.shape
        q,k,v=self.qkv(rms(x)).view(b,t,3,2,8).permute(2,0,3,1,4).unbind()
        probe=getattr(self,'probe',None)
        if use_rope:
            q0,k0=q,k
            q,k=rotate(q),rotate(k)
            if probe:probe.rope(self.tag+'.rope',q0,k0,q,k)
        scores=q@k.transpose(-1,-2)/math.sqrt(8)
        mask=torch.ones(t,t,dtype=torch.bool).triu(1)
        if intervention and intervention[0]=='edge':
            _,h,i,j=intervention
            if i==0: raise ValueError('Cannot mask the only available key')
            scores[:,h,i,j]=-torch.inf
        a=scores.masked_fill(mask,-torch.inf).softmax(-1)
        if probe:probe.attention(self.tag+'.attention',scores,a,mask)
        mix=a@v
        if intervention and intervention[0]=='head':
            mix[:,intervention[1]]=0
        y=x+self.out(mix.transpose(1,2).reshape(b,t,16))
        norm=rms(y)
        if probe:probe.tap(self.tag+'.norm','RMSNorm',x=y,y=norm)
        mlp=self.up(norm)
        act=F.relu(mlp)
        if probe:probe.tap(self.tag+'.relu','ReLU',x=mlp,y=act)
        return y+self.down(act)


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(len(WORDS),16)
        self.blocks=nn.ModuleList([Block(),Block()])
        self.readout=nn.Linear(16,len(WORDS),bias=False)

    def forward(self,ids,cut=None,use_rope=True):
        x=self.emb(ids)
        for i,block in enumerate(self.blocks):
            x=block(x,cut[1:] if cut and cut[0]==i else None,use_rope)
        return self.readout(rms(x))


class TinyVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Conv2d(1,4,3)
        self.relu=nn.ReLU()
        self.pool=nn.MaxPool2d(2)
        self.fc=nn.Linear(36,4)

    def forward(self,x):
        return self.fc(self.pool(self.relu(self.conv(x))).flatten(1))


def template(kind,offset=0):
    def bit(i,j):
        return int([j==3+offset,i==3+offset,i-j==offset,
                    j==3+offset or i==3+offset][kind])
    return [[bit(i,j) for j in range(8)] for i in range(8)]


def encode(tensor):
    return base64.b64encode(tensor.detach().contiguous().numpy().astype('<f4',copy=False).tobytes()).decode('ascii')


class Experiment:
    def __init__(self,seed=19):
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        self.seed=seed
        self.lm=TinyLM()
        self.cnn=TinyVision()
        self.models=nn.ModuleDict(dict(lm=self.lm,cnn=self.cnn))
        self.optim=torch.optim.Adam(self.models.parameters(),lr=LR,foreach=False)
        # Controlled association: same middle words, different final nouns.
        self.ids=torch.tensor([[n,4+(n+a)%4,8,9+n] for n in range(4) for a in (0,0,1,2,3)])
        self.images=torch.tensor([template(c,o) for c in range(4) for o in (-1,0,1)],dtype=torch.float32)[:,None]
        self.labels=torch.arange(4).repeat_interleave(3)
        self.step=0
        self.probe=Probe(self.models,values=True,sample=96,max_calls=32)
        for i,b in enumerate(self.lm.blocks):
            b.probe=self.probe
            b.tag='lm.blocks.'+str(i)

    def info(self):
        names=[(n,list(p.shape)) for n,p in self.models.named_parameters()]
        return dict(type='lab',name='NeuralScope Lab',control=True,lab=dict(
            schema=1,words=WORDS,labels=LABELS,tensors=names,images=[template(i) for i in range(4)],
            lr=LR,limit=LIMIT,seed=self.seed,corpus=self.ids.tolist()))

    def capture(self):
        t=time.perf_counter()
        named=list(self.models.named_parameters())
        old=torch.cat([p.detach().flatten() for _,p in named])
        self.optim.zero_grad(set_to_none=True)
        self.probe.start()
        logits=self.lm(self.ids[:,:-1])
        loss=F.cross_entropy(logits.flatten(0,1),self.ids[:,1:].flatten())
        inputs=(self.images+.12*torch.randn_like(self.images)).clamp(0,1)
        visual=F.cross_entropy(self.cnn(inputs),self.labels)
        (loss+visual).backward()
        grads=torch.cat([p.grad.flatten() for _,p in named])
        self.probe.before_step()
        if self.step:
            self.optim.step()
        trace=self.probe.finish(self.optim)
        weights=torch.cat([p.detach().flatten() for _,p in named])
        delta=weights-old
        rows=[]
        i=0
        for n,p in named:
            j=i+p.numel()
            rows.append(dict(name=n,count=p.numel(),w=float(weights[i:j].norm()),g=float(grads[i:j].norm()),
                             d=float(delta[i:j].norm()),peak=float(grads[i:j].abs().max())))
            i=j
        with torch.no_grad():
            endings=self.lm(self.ids[:,:-1])[:,-1].argmax(-1)
            acc=float((endings==self.ids[:,-1]).float().mean()*100)
            images=float((self.cnn(self.images).argmax(-1)==self.labels).float().mean()*100)
        frame=dict(t=self.step,trace=trace,lab=dict(w=encode(weights),g=encode(grads),batch=encode(inputs)),
                   layers=rows,metrics=dict(loss=loss.item(),vision=visual.item(),acc=acc,images=images,
                   norm=grads.norm().item(),update=delta.norm().item(),weight=weights.norm().item(),
                   lr=LR,ms=(time.perf_counter()-t)*1000))
        self.step+=1
        return frame

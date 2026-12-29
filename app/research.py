"""Non-mutating PyTorch measurements for eager training, and explicit functional-operation taps."""
import fnmatch
import math
import time
import threading
import queue
import warnings
import weakref
import torch

from neuralscope import Scope


def tensors(obj, path='', depth=0):
    if torch.is_tensor(obj):
        yield (path,obj)
    elif depth<3 and isinstance(obj,(list,tuple,dict)):
        items=obj.items() if isinstance(obj,dict) else enumerate(obj)
        for k,v in items:
            yield from tensors(v,path+'/'+str(k)[:40],depth+1)


def flat_sample(x,n):
    x=x.detach()
    if x.layout != torch.strided:
        return None
    if x.is_complex(): return None
    if x.is_quantized:return None
    if x.is_contiguous():return x.view(-1)[:n].clone()
    # Restrict the materialized region of a non-contiguous view before copying.
    shape=[]
    for size in reversed(x.shape):
        take=min(size,n)
        shape.insert(0,slice(0,take))
        n=max(1,n//max(take,1))
    return x[tuple(shape)].contiguous().view(-1).clone()


def packet(x,values):
    shape,device,dtype,count,z=x
    rec=dict(shape=shape,device=device,dtype=dtype,count=count)
    if z is None or not z.numel():
        return rec
    # FP32 representation is for display, not checkpoint restoration.
    a=z.detach().float().cpu().double()
    ok=torch.isfinite(a)
    good=a[ok]
    rec.update(n=a.numel(),invalid=int((~ok).sum()))
    if good.numel():
        lo,hi=float(good.min()),float(good.max())
        hist=torch.histc(good,bins=16,min=lo,max=hi).int().tolist() if hi>lo else [len(good)]+[0]*15
        rec.update(mean=float(good.mean()),rms=float(good.norm()/math.sqrt(good.numel())),
                   std=float(good.std(unbiased=False)),zero=float((good==0).float().mean()*100),
                   low=lo,high=hi,hist=hist)
    if values:
        rec['v']=[float(t) if math.isfinite(t) else None for t in a.tolist()]
    return rec


class Probe:
    """Collect a bounded snapshot. Prepare it before forward, finish after optimizer.step."""
    def __init__(self,model,*,values=False,include=('*',),exclude=(),max_calls=36,
                 sample=256,gradients=True,parameters=True,inputs=True,outputs=True):
        self.include=(include,) if isinstance(include,str) else tuple(include)
        self.exclude=(exclude,) if isinstance(exclude,str) else tuple(exclude)
        self.values=values
        self.max_calls=max(1,min(128,max_calls))
        self.sample=max(1,min(sample,2048))
        self.gradients,self.parameters=gradients,parameters
        self.inputs,self.outputs=inputs,outputs
        self.active=False
        self.handles=[]
        self.hooks=[]
        self.modules={}
        self.serial=0
        self.failed=[]
        for name,mod in model.named_modules():
            name=name or 'model'
            if not self._match(name):continue
            if list(mod.children()) and not isinstance(mod,torch.nn.MultiheadAttention):continue
            self.modules[name]=mod
            self.handles.append(mod.register_forward_pre_hook(self._before(name),with_kwargs=True))
            self.handles.append(mod.register_forward_hook(self._after(name),with_kwargs=True))
        self.active=False

    def _match(self,name):
        return any(fnmatch.fnmatchcase(name,p) for p in self.include) and not any(fnmatch.fnmatchcase(name,p) for p in self.exclude)

    def start(self):
        self.cancel()
        self.serial+=1
        self.calls=[]
        self.pending={}
        self.seen={}
        self.used=0
        self.omitted=0
        self.failed=[]
        self.active=True
        self.begin=time.perf_counter()

    def cancel(self):
        self.active=False
        for handle in self.hooks: handle.remove()
        self.hooks.clear()
        self.calls=[]
        self.pending={}

    def _row(self,name,kind,config=''):
        if len(self.calls)>=self.max_calls:
            self.omitted+=1
            return None
        self.seen[name]=self.seen.get(name,0)+1
        row=dict(name=name[:140],kind=kind[:60],index=self.seen[name],config=config[:220],data={})
        self.calls.append(row)
        return row

    def _capture(self,row,key,x,grad=False):
        if row is None or not torch.is_tensor(x):return
        if key in row['data']:return
        if self.used>=18000 or len(row['data'])>=14:
            self.omitted+=1
            return
        try:
            z=flat_sample(x,min(self.sample,18000-self.used))
            if z is not None:self.used+=z.numel()
            row['data'][key]=(list(x.shape),str(x.device),str(x.dtype).split('.')[-1],x.numel(),z)
            if grad and self.gradients and x.requires_grad:
                ref=weakref.ref(self)
                seq=self.serial
                def collect(g):
                    probe=ref()
                    if probe is not None and probe.active and probe.serial==seq:
                        probe._capture(row,'∇ '+key,g)
                self.hooks.append(x.register_hook(collect))
        except (RuntimeError,ValueError,TypeError) as err:
            self.failed.append(type(err).__name__)

    def _before(self,name):
        def read(mod,args,kwargs):
            if not self.active:return
            config=mod.extra_repr() if type(mod).__module__.startswith('torch.nn.') else ''
            row=self._row(name,type(mod).__name__,config)
            self.pending.setdefault(name,[]).append(row)
            if row is None:return
            if self.inputs:
                for i,(path,v) in enumerate(tensors((args,kwargs))):
                    if i>=3:break
                    self._capture(row,'x' if i==0 else 'x'+path,v)
            if self.parameters:
                for k,v in list(mod.named_parameters(recurse=False))[:3]:
                    self._capture(row,k,v)
                for k,v in list(mod.named_buffers(recurse=False))[:2]:
                    self._capture(row,k,v)
            # A bounded, aligned view of the first input channel, even on large images.
            if (self.values and self.inputs and self.outputs and args and torch.is_tensor(args[0])
                and args[0].ndim==4 and args[0].shape[0] and args[0].shape[1]
                and isinstance(mod,(torch.nn.Conv2d,torch.nn.MaxPool2d,torch.nn.AvgPool2d))):
                def pair(v):
                    return list(v) if isinstance(v,(list,tuple)) else [v,v]
                if not isinstance(mod.padding,str) and getattr(mod,'padding_mode','zeros')=='zeros':
                    d=min(16,int(math.sqrt(self.sample)))
                    a=args[0][0,0,:d,:d]
                    row['spatial']=dict(size=pair(mod.kernel_size),stride=pair(mod.stride or mod.kernel_size),
                        pad=pair(mod.padding),dilation=pair(getattr(mod,'dilation',1)),
                        channels=getattr(mod,'in_channels',1)//getattr(mod,'groups',1),
                        bias=getattr(mod,'bias',None) is not None,side=d)
                    self._capture(row,'patch_in',a)
            row['_time']=time.perf_counter()
        return read

    def _after(self,name):
        def read(mod,args,kwargs,out):
            if not self.active or not self.pending.get(name):return
            row=self.pending[name].pop()
            if row is None:return
            row['us']=round((time.perf_counter()-row.pop('_time'))*1e6,2)
            if self.outputs:
                for i,(path,v) in enumerate(tensors(out)):
                    if i>=3:break
                    self._capture(row,'y' if i==0 else 'y'+path,v,True)
                    if i==0 and 'spatial' in row and v.ndim==4 and v.shape[0] and v.shape[1]:
                        d=row['spatial']['side']
                        self._capture(row,'patch_out',v[0,0,:d,:d])
        return read

    def tap(self,name,kind='Tensor',**fields):
        """Attach measured tensors to one named functional operation."""
        if not self.active or not self._match(name):return
        row=self._row(name,kind)
        for key,x in fields.items():
            self._capture(row,key[:50],x,True)

    def rope(self,name,q_before,k_before,q_after,k_after):
        """Provide actual pre/post tensors [B,H,T,D] with interleaved pairs."""
        self.tap(name,'RoPE',q0=q_before,k0=k_before,q=q_after,k=k_after)

    def attention(self,name,scores,probabilities,mask=None):
        """Provide actual scores and attention probabilities [B,H,Q,K]. True mask = blocked."""
        self.tap(name,'Attention',scores=scores,prob=probabilities,mask=mask)

    def before_step(self):
        if not self.active or not self.parameters or not self.gradients:return
        for row in self.calls:
            mod=self.modules.get(row['name'])
            if mod is None:continue
            for name,p in list(mod.named_parameters(recurse=False))[:3]:
                if p.grad is not None:self._capture(row,'∇ '+name,p.grad)

    def finish(self,optimizer=None):
        self.active=False
        for handle in self.hooks:handle.remove()
        self.hooks.clear()
        for row in self.calls:
            row.pop('_time',None)
            mod=self.modules.get(row['name'])
            if mod is not None and self.parameters:
                for key,p in list(mod.named_parameters(recurse=False))[:3]:
                    old=row['data'].get(key)
                    if old is not None and old[-1] is not None:
                        now=flat_sample(p,old[-1].numel())
                        if now is not None and now.numel()==old[-1].numel():
                            self._capture(row,'Δ '+key,now.float()-old[-1].float())
                    if optimizer is not None and key=='weight':
                        state=optimizer.state.get(p,{})
                        for slot in ('exp_avg','exp_avg_sq','momentum_buffer'):
                            if slot in state:self._capture(row,slot,state[slot])
            row['data']={k:packet(v,self.values) for k,v in row['data'].items()}
        trace=dict(calls=self.calls,omitted=self.omitted,failed=self.failed[:4],values=self.values,sample=self.sample)
        self.calls=[]
        return trace

    def close(self):
        self.cancel()
        for handle in self.handles: handle.remove()
        self.handles.clear()


class ResearchMonitor:
    """Attach to a training project. No replacement of forward/backward or of the optimizer."""
    def __init__(self,model,optimizer,*,every=20,name='PyTorch research',auto_open=True,ip=None,nvidia=None,
                 system=True,auto=True,**capture):
        self.model=model
        self.optimizer=optimizer
        self.every=max(1,int(every))
        self.count=0
        self.open_step=False
        self.frame_queue=queue.Queue(maxsize=3)
        self.skipped=0
        self.error=None
        self.closed=False
        self.auto=auto
        self.handles=[]
        self.scope=Scope(name,auto_open=auto_open,ip=ip,nvidia=nvidia,system=system)
        self.scope.metadata.update(type='research',every=self.every,optimizer=type(optimizer).__name__)
        if auto:
            self.handles.append(model.register_forward_pre_hook(self._start))
        self.probe=Probe(model,**capture)
        if auto:
            self.handles.extend([optimizer.register_step_pre_hook(self._before),
                                 optimizer.register_step_post_hook(self._after)])
        self.thread=threading.Thread(target=self._send,daemon=True)
        self.thread.start()

    def _send(self):
        while True:
            payload=self.frame_queue.get()
            try:
                if payload is None:return
                if self.error is None:
                    self.scope.log(**payload)
            except Exception as exc:
                self.error=str(exc)
                warnings.warn('Telemetry stopped: '+self.error)
            finally:
                self.frame_queue.task_done()

    def _start(self,module,args):
        if module.training and torch.is_grad_enabled() and not self.open_step:self.begin()

    def begin(self):
        if self.open_step:self.probe.cancel()
        self.count+=1
        self.open_step=True
        self.measures={}
        self.sampled=(self.count==1 or self.count%self.every==0) and self.error is None
        self.start_time=time.perf_counter()
        if self.sampled:self.probe.start()

    def log(self,**metrics):
        if self.open_step and self.sampled:
            for k,v in metrics.items():
                self.measures[k]=v.detach() if torch.is_tensor(v) else v

    def _before(self,*_):
        if self.open_step and self.sampled:
            self.probe.before_step()
            self.pre=time.perf_counter()

    def _after(self,*_):
        if not self.open_step:return
        self.open_step=False
        if not self.sampled:return
        end=time.perf_counter()
        try:
            self._publish(end)
        except Exception as exc:
            self.probe.cancel()
            self.error=str(exc)
            warnings.warn('Telemetry stopped: '+self.error)

    def _publish(self,end):
        trace=self.probe.finish(self.optimizer)
        metrics={}
        for k,v in self.measures.items():
            try:metrics[str(k)]=float(v)
            except (TypeError,RuntimeError,ValueError):
                warnings.warn('Expected a scalar for '+str(k))
        invalid=sum(a.get('invalid',0) for o in trace['calls'] for a in o['data'].values())
        metrics.update(invalid=invalid,omitted=trace['omitted'],
                       capture_ms=(time.perf_counter()-end)*1000)
        group=self.optimizer.param_groups[0]
        metrics.update(ms=(end-self.start_time)*1000,optim_ms=(end-self.pre)*1000,
                       lr=float(group['lr']),skipped=self.skipped,ops=len(trace['calls']))
        cuda=next((p.device for p in self.model.parameters() if p.is_cuda),None)
        if self.scope.system and cuda:
            metrics.update(vram=torch.cuda.memory_allocated(cuda)/1048576,
                           reserved=torch.cuda.memory_reserved(cuda)/1048576)
        flags=[]
        if invalid:flags.append('NaN / Inf in samples · '+str(invalid))
        if trace['failed']:flags.append('Capture error · '+str(trace['failed'][0]))
        payload=dict(metrics=metrics,step=self.count,trace=trace,warnings=flags)
        try:self.frame_queue.put_nowait(payload)
        except queue.Full:self.skipped+=1

    def before_step(self):
        if self.auto:raise RuntimeError('Manual calls require auto=False')
        self._before()

    def end(self,**metrics):
        if self.auto:raise RuntimeError('Manual calls require auto=False')
        self.log(**metrics)
        self._after()

    def flush(self):
        self.frame_queue.join()
        if self.error:raise RuntimeError(self.error)

    def wait(self):
        self.flush()
        self.scope.wait()

    def close(self):
        if self.closed:return
        self.closed=True
        for h in self.handles:h.remove()
        self.probe.close()
        self.frame_queue.put(None)
        self.thread.join()
        self.scope.close()

    def __enter__(self):return self
    def __exit__(self,*_):self.close()

"""NeuralScope SDK. Standard library transport with optional PyTorch integration."""
import atexit
import http.client
import ipaddress
import json
import math
import os
from pathlib import Path
import platform
import secrets
import shutil
import socket
import subprocess
import sys
import time
import threading
import webbrowser

ROOT = Path(__file__).resolve().parent


def binary():
    system = {'win32': 'windows', 'darwin': 'macos'}.get(sys.platform, 'linux')
    arch = 'arm64' if platform.machine().lower() in ('aarch64', 'arm64') else 'x64'
    return ROOT / 'bin' / ('scope-' + system + '-' + arch + ('.exe' if system == 'windows' else ''))


def build():
    dest = binary()
    dest.parent.mkdir(exist_ok=True)
    if os.name == 'nt' and shutil.which('cl'):
        cmd = ['cl', '/std:c++17', '/EHsc', '/O2', '/utf-8', 'server.cpp', 'ws2_32.lib', '/Fe:' + str(dest)]
    else:
        compiler = os.environ.get('CXX') or shutil.which('c++') or shutil.which('g++')
        if not compiler:
            raise RuntimeError('Install a C++17 compiler (macOS: xcode-select --install).')
        cmd = [compiler, '-std=c++17', '-O1', '-pthread', 'server.cpp', '-o', str(dest)]
        if os.name == 'nt':
            cmd += ['-lws2_32', '-static']
    print('Building NeuralScope C++ ...', flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def lan_address(explicit=None):
    prefixes = [ipaddress.ip_network(x) for x in ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')]
    def allowed(x):
        return any(ipaddress.ip_address(x) in block for block in prefixes)
    if explicit:
        if not allowed(explicit):
            raise ValueError('Use the private IPv4 address of your Wi-Fi or Ethernet adapter')
        return explicit
    # UDP connect chooses an interface. No packet is sent.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(('192.168.1.1', 9))
            addr = s.getsockname()[0]
            if allowed(addr):
                return addr
    except OSError:
        pass
    try:
        for x in socket.gethostbyname_ex(socket.gethostname())[2]:
            if allowed(x):
                return x
    except OSError:
        pass
    return ''


def launch(url):
    options = ['msedge', 'google-chrome', 'chromium', 'chromium-browser', 'brave-browser']
    if sys.platform == 'darwin':
        options += ['/Applications/' + app + '.app/Contents/MacOS/' + app
                    for app in ('Google Chrome', 'Microsoft Edge', 'Brave Browser')]
    if sys.platform == 'win32':
        for name in ('ProgramFiles(x86)', 'ProgramFiles', 'LOCALAPPDATA'):
            if os.getenv(name):
                for part in ('Microsoft/Edge/Application/msedge.exe', 'Google/Chrome/Application/chrome.exe'):
                    options.append(str(Path(os.environ[name]) / part))
    for app in options:
        exe = shutil.which(app)
        if exe:
            try:
                subprocess.Popen([exe, '--app=' + url, '--window-size=1380,900'])
                return
            except OSError:
                continue
    webbrowser.open_new(url)


class Nvidia:
    """Optional board metrics, sampled independently of the training loop."""
    def __init__(self,index):
        self.data={}
        self.stop=threading.Event()
        exe=shutil.which("nvidia-smi")
        if not exe:
            print("nvidia-smi not found. Board metrics disabled.",file=sys.stderr)
            return
        if not isinstance(index,int) or index < 0:
            raise ValueError("nvidia must be a non-negative device index")
        self.command=[exe, "-i", str(index),
                      "--query-gpu=utilization.gpu,temperature.gpu,power.draw,memory.used,memory.total",
                      "--format=csv,noheader,nounits"]
        threading.Thread(target=self.worker,daemon=True).start()

    def worker(self):
        names=("gpu","temperature","power","boardUsed","boardTotal")
        while not self.stop.is_set():
            try:
                line=subprocess.check_output(self.command,text=True,stderr=subprocess.DEVNULL,
                     timeout=3,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                fresh={}
                for name,val in zip(names,line.strip().split(',')):
                    try:
                        fresh[name]=float(val)
                    except ValueError:
                        pass
                self.data=fresh
            except (OSError,subprocess.SubprocessError):
                self.data={}
            self.stop.wait(2)


class Sampler:
    """Process CPU as percentage of one core. Optional resident memory via psutil."""
    def __init__(self):
        try:
            import psutil
            self.proc = psutil.Process()
        except (ImportError, OSError):
            self.proc = None
        self.last = time.perf_counter(), time.process_time()
        self.start = self.last[0]
        self.data = {}

    def read(self):
        wall, cpu = time.perf_counter(), time.process_time()
        elapsed = wall - self.last[0]
        if elapsed > .4:
            self.data['cpu'] = (cpu-self.last[1])*100/elapsed
            self.last = wall, cpu
        if self.proc:
            try:
                self.data['ram'] = self.proc.memory_info().rss / 1048576
            except Exception:
                pass
        elif sys.platform.startswith('linux'):
            try:
                self.data['ram'] = int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 1048576
            except (OSError, ValueError, IndexError):
                pass
        return dict(self.data, elapsed=wall-self.start)


def finite_tree(item, warnings):
    if isinstance(item, float) and not math.isfinite(item):
        warnings.add('NaN / Inf')
        return None
    if isinstance(item, dict):
        return {k: finite_tree(v, warnings) for k, v in item.items()}
    if isinstance(item, (list, tuple)):
        return [finite_tree(x, warnings) for x in item]
    return item


class Scope:
    """Owns the C++ process. Use .log() for framework-independent scalar telemetry."""
    def __init__(self, name='Training', *, auto_open=True, ip=None, port=8765, system=True, nvidia=None):
        self.name = name
        self.metadata = {}
        self.auto_open = auto_open
        self.system = Sampler() if system else None
        self.ip = lan_address(ip)
        self.writer = secrets.token_hex(32)
        self.admin = secrets.token_hex(32)
        path = binary()
        if not path.exists():
            build()
        if os.name != 'nt' and not os.access(path, os.X_OK):
            path.chmod(path.stat().st_mode | 0o100)
        self.proc = subprocess.Popen([str(path)], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, encoding='utf-8')
        atexit.register(self.close)
        cfg = dict(writer=self.writer, admin=self.admin, ip=self.ip, port=port)
        self.proc.stdin.write(json.dumps(cfg)+'\n')
        self.proc.stdin.flush()
        out = self.proc.stdout.readline().strip()
        if not out.isdigit():
            self.close()
            raise RuntimeError('C++ server failed to start. Try rebuilding with python build.py')
        self.port = int(out)
        self.url = f'http://127.0.0.1:{self.port}/#'+self.admin
        self.http = http.client.HTTPConnection('127.0.0.1', self.port, timeout=5)
        self.started = False
        self.n = 0
        self.board = Nvidia(nvidia) if nvidia is not None else None

    def send(self, **packet):
        if self.board and 'frame' in packet:
            packet['frame']['metrics'].update(self.board.data)
        data = json.dumps(packet, allow_nan=False, separators=(',', ':')).encode()
        if len(data) > 1024*1024:
            raise ValueError('Packet over 1 MiB. Reduce the snapshot or use summary mode.')
        headers = {'Authorization': 'Bearer '+self.writer, 'Content-Type': 'application/json'}
        # If the server closed an idle keep-alive socket between slow batches,
        # open a new connection before posting the next measurement.
        if self.http.sock and time.monotonic() - getattr(self, '_sent', 0) > 1:
            self.http.close()
        self.http.request('POST', '/publish', data, headers)
        res = self.http.getresponse()
        self._sent = time.monotonic()
        body = res.read()
        if res.status != 200:
            raise RuntimeError(f'Publish error {res.status}')
        if not self.started:
            self.started = True
            print('NeuralScope | Ctrl+C to stop\n'+self.url, flush=True)
            if self.auto_open:
                launch(self.url)
        return json.loads(body)['actions']

    def log(self, metrics, *, step=None, **extra):
        self.n += 1
        if self.system:
            metrics = {**self.system.read(), **metrics}
        flags = set()
        frame = finite_tree(dict(t=int(step if step is not None else self.n), metrics=metrics, **extra), flags)
        frame['warnings'] = sorted(flags.union(frame.get('warnings', [])))
        args = {} if self.started else dict(info={'name': self.name, 'control': False, 'type': 'metrics', **self.metadata})
        return self.send(frame=frame, status={'running': True}, **args)

    def wait(self):
        if self.started:
            self.send(status={'running': False, 'done': True})
        try:
            self.proc.wait()
        except KeyboardInterrupt:
            pass
        finally:
            self.close()

    def close(self):
        atexit.unregister(self.close)
        if getattr(self,"board",None):
            self.board.stop.set()
        if hasattr(self, 'http'):
            self.http.close()
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=6)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.terminate()
                self.proc.wait()
        if not self.proc.stdin.closed:
            self.proc.stdin.close()
        self.proc.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class TorchMonitor:
    """Sample real optimizer steps. Aggregate large tensors without publishing raw weights."""
    def __init__(self, model, optimizer, *, every=10, activations=True, deltas=True,
                 system=True, max_layers=64, name='PyTorch', graph_input=None, **options):
        import torch
        self.torch, self.model, self.opt = torch, model, optimizer
        self.every, self.limit = max(1, every), max_layers
        self.activations, self.deltas = activations, deltas
        self.graph_input = graph_input
        self.graph_blocks = self._graph_setup() if graph_input is not None else []
        if self.graph_blocks and not deltas:
            raise ValueError('Graph snapshots require deltas=True')
        self.scope = Scope(name, system=system, **options)
        self.scope.metadata.update(type='torch',optimizer=type(optimizer).__name__,every=self.every)
        if self.graph_blocks:
            shape=[self.graph_blocks[0][0].in_features]+[block[0].out_features for block in self.graph_blocks]
            self.scope.metadata.update(graph=True,shape=shape,sparse=False)
        self.count, self.before, self.outputs, self.hooks = 0, {}, {}, []
        self.pending = False
        self.sample = False
        self.params = [(n, p) for n, p in model.named_parameters() if p.numel() and p.is_floating_point()]
        self.device = next((p.device for n,p in self.params if p.is_cuda), None)
        if activations:
            for n, module in model.named_modules():
                if not list(module.children()) and len(self.hooks) < max_layers:
                    self.hooks.append(module.register_forward_hook(self._hook(n or 'output')))

    def _graph_setup(self):
        nn = self.torch.nn
        if type(self.model) is not nn.Sequential:
            raise ValueError('graph_input requires a flat nn.Sequential')
        blocks=[]
        for layer in self.model:
            if type(layer) is nn.Linear and layer.bias is not None:
                if blocks and layer.in_features != blocks[-1][0].out_features:
                    raise ValueError('Incompatible Linear shapes')
                blocks.append([layer])
            elif blocks and type(layer) in (nn.Tanh,nn.ReLU,nn.Sigmoid,nn.Identity,nn.GELU):
                blocks[-1].append(layer)
            else:
                raise ValueError('Graph supports Linear with bias and elementwise activations only')
        if not 1<=len(blocks)<=7 or max(max(b[0].in_features,b[0].out_features) for b in blocks)>32:
            raise ValueError('Graph limit: 1–7 Linear layers, width up to 32. Omit graph_input for summaries.')
        if len(list(self.model.parameters()))!=2*len(blocks):
            raise ValueError('Use summary mode for shared parameters')
        self.graph_input=self.torch.as_tensor(self.graph_input).reshape(1,-1).to(blocks[0][0].weight).detach()
        if self.graph_input.numel()!=blocks[0][0].in_features:
            raise ValueError('graph_input must be a single feature vector')
        return blocks

    def _snapshot(self):
        torch=self.torch
        params={p:n for n,p in self.params}
        x=self.graph_input
        result=dict(w=[],g=[],d=[],mask=[],events=[],probe=[x.flatten().tolist()])
        for block in self.graph_blocks:
            layer=block[0]
            w,b=layer.weight,layer.bias
            if w.grad is None or b.grad is None:
                return dict(warnings=['Missing Linear gradients'])
            def pack(a,c):
                return torch.cat((a,c[:,None]),dim=1).flatten().tolist()
            result['w'].append(pack(w,b))
            result['g'].append(pack(w.grad,b.grad))
            result['d'].append(pack(w-self.before[params[w]],b-self.before[params[b]]))
            result['mask'].append([1]*(w.numel()+b.numel()))
            # Explicit probe uses functional operations to avoid re-running user hooks.
            x=torch.nn.functional.linear(x,w,b)
            for act in block[1:]:
                if type(act) is torch.nn.ReLU:
                    x=torch.relu(x)
                elif type(act) is torch.nn.Tanh:
                    x=torch.tanh(x)
                elif type(act) is torch.nn.Sigmoid:
                    x=torch.sigmoid(x)
                elif type(act) is torch.nn.GELU:
                    x=torch.nn.functional.gelu(x,approximate=act.approximate)
            result['probe'].append(x.flatten().tolist())
        if not all(math.isfinite(v) for key in ('w','g','d','probe') for row in result[key] for v in row):
            return dict(warnings=['NaN / Inf'])
        return result

    def _hook(self, name):
        def read(module, inputs, out):
            if self.sample and self.pending and self.torch.is_tensor(out) and out.numel() and out.is_floating_point():
                # Bounded deterministic sample, no graph retained.
                v = out.detach()
                if not v.is_contiguous() and v.numel() > 262144:
                    return
                x = v.reshape(-1)[::max(1, math.ceil(v.numel()/4096))].float()
                self.outputs[name] = (x.abs().mean(), (x == 0).float().mean()*100)
        return read

    def begin(self):
        if self.pending:
            raise RuntimeError('Call end() after optimizer.step()')
        self.pending = True
        self.count += 1
        self.sample = self.count == 1 or self.count % self.every == 0
        self.outputs.clear()
        if self.sample:
            self.start = time.perf_counter()

    def before_step(self):
        if not self.pending:
            raise RuntimeError('Call begin() before forward')
        if self.sample and self.deltas:
            self.before = {n:p.detach().clone() for n,p in self.params}

    def end(self, loss, *, batch_size=None, **metrics):
        if not self.pending:
            raise RuntimeError('Call begin() before forward')
        self.pending = False
        if not self.sample:
            return
        if self.deltas and len(self.before) != len(self.params):
            raise RuntimeError('Call before_step() immediately before optimizer.step()')
        torch = self.torch
        with torch.no_grad():
            loss_value = float(loss.detach()) if torch.is_tensor(loss) else float(loss)
            dt = time.perf_counter() - self.start
            snapshot=self._snapshot() if self.graph_blocks else {}
            rows = []
            sw = sg = sd = 0.
            peak = 0.
            missing = 0
            for n,p in self.params:
                w = float(p.detach().norm(dtype=torch.float64 if p.dtype==torch.float64 else torch.float32))
                g = p.grad
                if g is None:
                    missing += 1
                elif g.is_sparse:
                    g = g.coalesce().values()
                gn = float(g.float().norm()) if g is not None else None
                mx = float(g.abs().max()) if g is not None and g.numel() else 0.
                dn = float((p.detach() - self.before.pop(n)).float().norm()) if self.deltas else None
                sw += w*w
                sg += (gn or 0.)**2
                sd += (dn or 0.)**2
                peak = max(mx,peak)
                if len(rows) < self.limit:
                    rows.append(dict(name=n, count=p.numel(), w=w, g=gn, d=dn, peak=mx))
            m = {str(k):float(v.detach() if torch.is_tensor(v) else v) for k,v in metrics.items()}
            m.update(loss=loss_value, lr=float(self.opt.param_groups[0]['lr']), weight=math.sqrt(sw),
                     norm=math.sqrt(sg), peak=peak, ms=dt*1000, missing=missing)
            if self.deltas:
                m.update(update=math.sqrt(sd), ratio=math.sqrt(sd)/(math.sqrt(sw)+1e-20))
            if batch_size:
                m['throughput'] = batch_size / max(1e-12, dt)
            if self.scope.system and any(p.device.type=='mps' for _,p in self.params) and hasattr(torch.mps,'current_allocated_memory'):
                m['mps']=torch.mps.current_allocated_memory()/1048576
            if self.device and self.scope.system:
                m.update(vram=torch.cuda.memory_allocated(self.device)/1048576,
                         reserved=torch.cuda.memory_reserved(self.device)/1048576,
                         maxvram=torch.cuda.max_memory_allocated(self.device)/1048576)
            acts = [dict(name=n, mean=float(a), zero=float(z)) for n,(a,z) in self.outputs.items()]
            self.scope.log(m,step=self.count,layers=rows,activations=acts,**snapshot)

    def close(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
        self.before.clear()
        self.scope.close()

    def wait(self):
        try:
            self.scope.wait()
        finally:
            self.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

"""NeuralScope interactive demo with a Python producer and the native server."""
import argparse
import math
import time
import network
from network import Network, BATCH, BATCHES, EPOCHS
from neuralscope import Scope, launch
from pathlib import Path

LIMIT = EPOCHS * BATCHES


class Demo:
    def __init__(self, sparse=True, speed=8, seed=42, lr=.012, summary=False):
        self.speed, self.summary = speed, summary
        self.reset(sparse, seed, lr)

    def reset(self,sparse,seed,lr):
        self.net = Network(sparse, seed)
        self.seed = seed
        network.LR = lr
        self.running, self.fresh, self.single = True, True, 0

    def info(self):
        meta = self.net.info()
        meta.update(name='Spiral MLP', type='demo', control=True, seed=self.seed, graph=not self.summary)
        if self.summary:
            del meta['points']
        return meta

    def control(self, cmd):
        op = cmd.get('op')
        if op == 'reset':
            seed, lr = cmd.get('seed',42), cmd.get('lr',.012)
            if type(seed) is int and 0 <= seed <= 999999 and isinstance(lr,(float,int)) and .00001 <= lr <= .1:
                self.reset(bool(cmd.get('sparse')),seed,lr)
        elif op == 'pause':
            self.running=False
        elif op == 'play' and self.net.step < LIMIT:
            self.running=True
        elif op == 'step' and self.net.step < LIMIT:
            self.running=False
            self.single+=1
        elif op == 'speed' and cmd.get('speed') in (1,4,8,16,32):
            self.speed=cmd['speed']

    def status(self):
        return dict(running=self.running,speed=self.speed,done=self.net.step>=LIMIT)

    def capture(self):
        begin = time.perf_counter()
        f = self.net.frame(not self.fresh)
        self.fresh = False
        elapsed = time.perf_counter()-begin
        if self.net.step >= LIMIT:
            self.running = False
            self.single = 0
        confusion = [[0,0],[0,0]]
        val = 0.
        acts = [[] for _ in network.SHAPE[1:]]
        for x,y in self.net.valid:
            a = self.net.forward(x)
            val -= math.log(max(a[-1][y],1e-30))
            confusion[y][int(a[-1][1]>.5)] += 1
            for row, output in zip(acts, a[1:]):
                row.extend(output)
        activations=[dict(name='L'+str(i+1),mean=sum(map(abs,a))/len(a),zero=sum(v==0 for v in a)*100/len(a))
                     for i,a in enumerate(acts)]
        conf=sum(max(a) for a in zip(acts[-1][::2],acts[-1][1::2]))/len(self.net.valid)
        f['metrics']=dict(loss=f.pop('loss'),acc=f.pop('acc')*100,norm=f.pop('norm'),val=val/len(self.net.valid),
                          confidence=conf*100,lr=network.LR,active=84 if self.net.sparse else 116)
        if f['t']:
            f['metrics'].update(ms=elapsed*1000,throughput=BATCH/elapsed)
        f.update(confusion=confusion,activations=activations)
        del f['probe']
        if self.summary:
            for k in ('w','d','g','mask','events'):
                del f[k]
        return f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dense',action='store_true')
    parser.add_argument('--summary',action='store_true',help='Omit connection snapshots and validation coordinates')
    parser.add_argument('--no-open',action='store_true')
    parser.add_argument('--ip',help='Private IPv4 of the Wi-Fi adapter, only used when sharing is enabled')
    parser.add_argument('--speed',type=int,choices=[1,4,8,16,32],default=8)
    parser.add_argument('--nvidia',type=int,default=None)
    args = parser.parse_args()
    lab_file = Path(__file__).resolve().parents[1] / 'Lab.html'
    demo = Demo(not args.dense,args.speed,summary=args.summary)
    with Scope(nvidia=args.nvidia,auto_open=not args.no_open,ip=args.ip) as scope:
        try:
            due=0.
            while True:
                now=time.perf_counter()
                packet={}
                if demo.fresh or demo.single or (demo.running and now>=due):
                    if demo.fresh:
                        packet['info']=demo.info()
                        packet['info']['openLab']=not args.no_open and lab_file.is_file()
                    elif demo.single:
                        demo.single-=1
                    packet['frame']=demo.capture()
                    packet['frame']['metrics'].update(scope.system.read())
                    due=now+1/demo.speed
                actions=scope.send(**packet,status=demo.status())
                for action in actions:
                    if action.get('op')=='open_lab' and not args.no_open and lab_file.is_file():
                        launch(lab_file.as_uri())
                        continue
                    demo.control(action)
                    due=0
                if not actions:
                    time.sleep(max(.001,min(.05,due-time.perf_counter())) if demo.running else .06)
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()

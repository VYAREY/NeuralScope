"""Start the two-model teaching lab, or replay the bundled measurement series."""
import argparse
import gzip
import json
from pathlib import Path
import time
from neuralscope import Scope

ROOT=Path(__file__).resolve().parent


def capture_file():
    from models_lab import Experiment,LIMIT
    lab=Experiment()
    data=dict(info=lab.info(),frames=[lab.capture() for _ in range(LIMIT+1)])
    with gzip.open(ROOT/'measurements.json.gz','wt',encoding='utf-8') as file:
        json.dump(data,file,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    return data


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--record',action='store_true',help='Regenerate the bundled trace')
    parser.add_argument('--replay',action='store_true',help='Read the trace without training')
    parser.add_argument('--no-open',action='store_true')
    parser.add_argument('--ip')
    parser.add_argument('--speed',type=int,choices=[1,4,8,16,32],default=1)
    args=parser.parse_args()
    if args.record:
        capture_file()
        return
    replay=args.replay
    if not replay:
        try:
            from models_lab import Experiment
            import numpy
        except ImportError:
            replay=True
            print('PyTorch or NumPy unavailable. Replaying a recording.',flush=True)
    if replay:
        with gzip.open(ROOT/'measurements.json.gz','rt',encoding='utf-8') as file:
            data=json.load(file)
    with Scope(auto_open=not args.no_open,ip=args.ip) as scope:
        speed=args.speed
        fresh=True
        while True:
            now=time.perf_counter()
            packet={}
            if fresh:
                if not replay:
                    lab=Experiment()
                meta=data['info'] if replay else lab.info()
                meta['recorded']=replay
                packet['info']=meta
                limit=meta['lab']['limit']
                running=True
                index=-1
                single=0
                due=0.
                fresh=False
            if index<limit and (single or (running and now>=due)):
                index+=1
                packet['frame']=data['frames'][index] if replay else lab.capture()
                if single: single-=1
                due=now+1/speed
                if index==limit:running=False
            for cmd in scope.send(**packet,status=dict(running=running,speed=speed,done=index==limit)):
                op=cmd.get('op')
                if op=='play' and index<limit:running=True
                if op=='pause':running=False
                if op=='reset':fresh=True
                if op=='step' and index<limit:running=False;single+=1
                if op=='speed' and cmd.get('speed') in (1,4,8,16,32):speed=cmd['speed']
                due=0.
            time.sleep(.025)


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:pass

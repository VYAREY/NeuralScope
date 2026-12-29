"""ResearchMonitor regression checks on real gradients and server replies."""
import unittest
import copy
import math
import json
import gzip
from pathlib import Path
from test_scope import call

try:
    import torch
    from torch import nn
except ImportError:
    torch=None

@unittest.skipIf(torch is None, 'PyTorch is optional for replay')
class ResearchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(33)
        torch.set_num_threads(1)

    def test_same_training(self):
        from research import ResearchMonitor
        net=nn.Sequential(nn.Linear(6,8),nn.BatchNorm1d(8),nn.ReLU(),nn.Dropout(.3),nn.Linear(8,3))
        other=copy.deepcopy(net)
        opt=torch.optim.AdamW(net.parameters(),lr=.004)
        ref=torch.optim.AdamW(other.parameters(),lr=.004)
        with ResearchMonitor(net,opt,auto_open=False,every=2,values=True,system=False) as m:
            for i in range(4):
                x=torch.randn(11,6)
                state=torch.random.get_rng_state()
                old=net[0].weight.detach().clone()
                def take_step(n,o,monitor=None):
                    o.zero_grad(set_to_none=True)
                    loss=n(x).square().mean()
                    if monitor:monitor.log(loss=loss)
                    loss.backward()
                    o.step()
                    return loss.item()
                loss=take_step(net,opt,m)
                endstate=torch.random.get_rng_state()
                torch.random.set_rng_state(state)
                self.assertEqual(loss,take_step(other,ref))
                self.assertTrue(torch.equal(endstate,torch.random.get_rng_state()))
                for a,b in zip(net.parameters(),other.parameters()):
                    self.assertTrue(torch.equal(a,b))
                    self.assertTrue(torch.equal(a.grad,b.grad))
                for a,b in zip(net.buffers(),other.buffers()):
                    self.assertTrue(torch.equal(a,b))
            m.flush()
            frames=call(m.scope.port,m.scope.admin)[1]['frames']
            self.assertEqual([f['t'] for f in frames],[1,2,4])
            op=frames[-1]['trace']['calls'][0]
            self.assertEqual(op['kind'],'Linear')
            data=op['data']
            self.assertEqual(data['weight']['v'],old.flatten().tolist())
            self.assertEqual(data['Δ weight']['v'],(net[0].weight-old).flatten().tolist())
            self.assertEqual(data['∇ weight']['v'],net[0].weight.grad.flatten().tolist())
            self.assertEqual(data['exp_avg']['v'],opt.state[net[0].weight]['exp_avg'].flatten().tolist())
            self.assertIn('∇ y',data)
        self.assertFalse(net._forward_pre_hooks)
        self.assertFalse(net[0]._forward_hooks)
        self.assertFalse(opt._optimizer_step_post_hooks)

    def test_selection_and_stats(self):
        from research import Probe
        n=nn.Sequential(nn.Linear(3,4),nn.ReLU(),nn.Linear(4,4))
        probe=Probe(n,exclude='1',sample=5,max_calls=3,gradients=False)
        probe.start()
        probe.tap('data','raw',x=torch.tensor([0.,float('nan'),float('inf'),-5.,5.,8.]))
        out=n(torch.rand(4,3))
        out.sum().backward()
        probe.before_step()
        probe.tap('loss',x=out)
        trace=probe.finish()
        probe.close()
        self.assertEqual([r['name'] for r in trace['calls']],['data','0','2'])
        self.assertEqual(trace['omitted'],1)
        a=trace['calls'][0]['data']['x']
        self.assertEqual((a['n'],a['invalid'],sum(a['hist'])),(5,2,3))
        for row in trace['calls']:
            for key,datum in row['data'].items():
                self.assertNotIn('v',datum)
                self.assertFalse(key.startswith('∇'))
        json.dumps(trace,allow_nan=False)

    def test_stride_and_padding(self):
        from research import Probe
        n=nn.Conv2d(3,8,3,stride=2,padding=1)
        x=torch.randn(2,3,95,96)
        p=Probe(n,values=True,sample=100)
        p.start()
        y=n(x)
        row=p.finish()['calls'][0]
        self.assertEqual(row['spatial']['stride'],[2,2])
        self.assertEqual(row['data']['patch_in']['v'],x[0,0,:10,:10].flatten().tolist())
        self.assertEqual(row['data']['patch_out']['v'],y[0,0,:10,:10].flatten().tolist())
        p.close()

    def test_manual(self):
        from research import ResearchMonitor
        n=nn.Linear(2,4)
        opt=torch.optim.SGD(n.parameters(),lr=.01)
        with ResearchMonitor(n,opt,auto=False,auto_open=False,system=False) as m:
            m.begin()
            loss=n(torch.randn(1,2)).sum()
            loss.backward()
            m.before_step()
            opt.step()
            m.end(loss=loss)
            m.flush()
            f=call(m.scope.port,m.scope.admin)[1]['frames'][0]
            self.assertEqual(f['metrics']['loss'],loss.item())
            self.assertIn('Δ weight',f['trace']['calls'][0]['data'])

    def test_saved_snapshot(self):
        from models_lab import Experiment
        import base64
        with gzip.open(Path(__file__).with_name('measurements.json.gz'),'rt',encoding='utf-8') as stream:
            doc=json.load(stream)
        self.assertEqual(len(doc['frames']),49)
        exp=Experiment()
        frame=doc['frames'][32]
        data=torch.frombuffer(bytearray(base64.b64decode(frame['lab']['w'])),dtype=torch.float32)
        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(data,exp.models.parameters())
            tokens=torch.tensor([[0,4,8]])
            def probability(cut):
                return exp.lm(tokens,cut=cut)[0,-1].softmax(-1)[9].item()
            self.assertAlmostEqual(probability(None),.9517,places=4)
            self.assertAlmostEqual(probability((0,'edge',0,2,0)),.1974,places=4)
            self.assertAlmostEqual(probability((1,'edge',0,2,0)),.949,places=3)
            q=exp.lm(torch.tensor([[0,4,8,9],[0,4,8,11]]))
            torch.testing.assert_close(q[0,:3],q[1,:3])
        self.assertLess(max(len(json.dumps(f)) for f in doc['frames']),1024*1024)

if __name__=='__main__':
    unittest.main()

"""Integration tests. No Wi-Fi interface needed, both roles run over test loopback sockets."""
import http.client
import json
import math
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit
from neuralscope import Scope, TorchMonitor
from train import Demo
from network import Network

def call(port, key, path='/stream', body=None):
    con = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
    con.request('GET' if body is None else 'POST', path, json.dumps(body) if body is not None else None,
                {'Origin':f'http://127.0.0.1:{port}', 'Authorization':'Bearer '+key, 'Content-Type':'application/json'})
    r = con.getresponse()
    data = r.read()
    con.close()
    return r.status, json.loads(data) if r.status==200 else None


class Tests(unittest.TestCase):
    def test_derivatives(self):
        net = Network()
        batch = net.train[:5]
        _, g = net.backward(batch)
        eps = 1e-5
        for l, mat in enumerate(net.w):
            for j, row in enumerate(mat):
                for i, initial in enumerate(row):
                    row[i] = initial + eps
                    a = net.backward(batch)[0]
                    row[i] = initial - eps
                    b = net.backward(batch)[0]
                    row[i] = initial
                    self.assertAlmostEqual((a-b)/(2*eps), g[l][j][i], places=7)

    def test_session_isolation(self):
        with Scope(auto_open=False) as a, Scope(auto_open=False) as b:
            self.assertNotEqual(a.port,b.port)
            a.log({'loss':1})
            b.log({'loss':2})
            for scope,n in [(a,1),(b,2)]:
                self.assertEqual(call(scope.port,scope.admin)[1]['frames'][0]['metrics']['loss'],n)
            self.assertEqual(call(a.port,b.admin)[0],403)

    def test_commands_and_norms(self):
        d=Demo()
        with Scope(auto_open=False) as s:
            s.send(info=d.info(),frame=d.capture(),status=d.status())
            self.assertEqual(call(s.port,s.admin,'/control',{'op':'pause'})[0],200)
            self.assertEqual(s.send(),[{'op':'pause'}])
            for i in range(32):
                f=d.capture()
            s.send(frame=f)
            got=call(s.port,s.admin,'/stream?gen=1&next=1')[1]['frames'][0]
            self.assertEqual(got['t'],32)
            self.assertEqual(len(got['events']),6)
            self.assertEqual(sum(sum(row) for row in got['mask']),104)
            self.assertAlmostEqual(got['metrics']['norm'],f['metrics']['norm'],places=7)
            self.assertAlmostEqual(got['metrics']['update'],math.sqrt(sum(v*v for r in f['d'] for v in r)))
            self.assertEqual(sum(map(sum,got['confusion'])),160)

    @patch('neuralscope.lan_address',return_value='127.0.0.1')
    def test_viewer_is_read_only(self,_):
        with Scope(auto_open=False) as s:
            s.log({'loss':.42})
            def share(key):
                return urlsplit(call(s.port,s.admin,'/share',dict(enable=True,key=key))[1]['url'])
            url=share('a'*48)
            self.assertEqual(call(url.port,url.fragment)[0],200)
            for path in ('/publish','/control','/share'):
                self.assertNotEqual(call(url.port,url.fragment,path,{})[0],200)
            self.assertEqual(call(s.port,url.fragment,'/control',{'op':'pause'})[0],403)
            call(s.port,s.admin,'/share',dict(enable=False))
            url2=share('b'*48)
            self.assertEqual(call(url2.port,url.fragment)[0],403)
            self.assertEqual(call(url2.port,url2.fragment)[0],200)

    def test_nonfinite(self):
        with Scope(auto_open=False) as s:
            s.log({'x':float('nan')})
            f=call(s.port,s.admin)[1]['frames'][0]
            self.assertIsNone(f['metrics']['x'])
            self.assertTrue(f['warnings'])

    def test_torch(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch not installed')
        net=torch.nn.Sequential(torch.nn.Linear(2,4),torch.nn.Tanh(),torch.nn.Linear(4,2))
        opt=torch.optim.Adam(net.parameters(),lr=.004)
        x=torch.tensor([[.6,.1]])
        with TorchMonitor(net,opt,graph_input=x,auto_open=False) as mon:
            mon.begin()
            loss=net(x).square().sum()
            loss.backward()
            old=net[0].weight.detach().clone()
            mon.before_step()
            opt.step()
            mon.end(loss,custom=9.)
            f=call(mon.scope.port,mon.scope.admin)[1]['frames'][0]
            self.assertEqual(f['metrics']['custom'],9)
            self.assertEqual(f['probe'][-1],net(x)[0].tolist())
            self.assertAlmostEqual(f['d'][0][0],float((net[0].weight.detach()-old)[0,0]))
            self.assertAlmostEqual(f['g'][0][0],float(net[0].weight.grad[0,0]))
            self.assertTrue(f['activations'])


if __name__=='__main__':
    unittest.main()

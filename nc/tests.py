import unittest,concurrent.futures
from closed import *
class Test(unittest.TestCase):
    def test_checkpoint(self):
        s=session('delta101')
        s.observe(features(np.array([2]),np.array([3]))[0].numpy())
        snap=s.checkpoint()
        with self.assertRaises(ValueError):session('delta203').restore_verified(snap)
        bad=session('delta101')
        bad.scope='another'
        with self.assertRaises(ValueError):bad.restore_verified(snap)
        gold=session('delta101').restore_verified(snap)
        self.assertEqual(gold.checkpoint(),snap)
        for a in [np.full((1,128),np.nan,'f'),np.zeros((1,129),'f'),np.zeros(128,'f')]:
            with self.assertRaises(ValueError):gold.core.restore({'m':a})
        snap['payload']['tick']=9
        with self.assertRaises(ValueError):gold.restore_verified(snap)
    def test_queries(self):
        s=session('delta101')
        i,v,_,_=make(93002,1,1)
        for x in features(i,v)[0]:s.observe(x)
        snap=s.checkpoint()
        q=queries(1)[0].numpy()
        def read(j):return s.core.readout(s.state,q[j])
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            logits=list(pool.map(read,list(range(16))*2))
        np.testing.assert_array_equal(logits[:16],logits[16:])
        np.testing.assert_array_equal(np.argmax(logits[:16],1),replay(i,v)[0])
        self.assertEqual(snap,s.checkpoint())
    def test_pair(self):
        for z in range(2):
            i,v,h,p=make(93001+z,z,512)
            a=features(i,v).sum(1).numpy()
            np.testing.assert_array_equal(a[::2],a[1::2])
            np.testing.assert_array_equal(i[::2]//4,i[1::2]//4)
            np.testing.assert_array_equal(replay(i,v),target(i,v).numpy())
            self.assertTrue(np.all((i[::2]!=i[1::2]).sum(1)==2))
if __name__=='__main__':unittest.main()

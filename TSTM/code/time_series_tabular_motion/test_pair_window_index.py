import unittest
import tempfile
import numpy as np
from .pair_window_index import PairWindowIndex


class PairWindowIndexTests(unittest.TestCase):
    def setUp(self):
        self.raw=np.random.default_rng(41).normal(size=(4,9,3));self.raw[0,2,2]=np.nan
        self.subjects=np.array(['a','a','b','c']);self.train=np.array([0,2,3])  # clip 1 is held out

    def index(self,chunk=3):
        return PairWindowIndex(self.raw,self.train,self.subjects,{'group':[0,1]},np.zeros(3),np.ones(3),top_k=5,anchors=8,chunk_size=chunk)

    def brute(self,length):
        rows=[];vectors=[]
        for d in range(max(1,int(np.ceil(length*.7))),min(8,int(np.ceil(length*1.4)))+1):
            for clip in self.train:
                for start in range(9-d):
                    if not np.isfinite(self.raw[clip,start:start+d+1]).all():continue
                    phase=np.linspace(start,start+d,5)
                    vectors.append(np.stack([np.interp(phase,np.arange(9),self.raw[clip,:,col]) for col in (0,1)],axis=1).reshape(-1))
                    rows.append((clip,start,start+d))
        return np.asarray(rows),np.asarray(vectors)

    def test_exhaustive_neighbors_and_subject_excluded_calibration(self):
        rows,vectors=self.brute(3);index=self.index()
        query=np.stack((vectors[-2],vectors[4]+.03));found,calibration=index.search('group',3,query)
        for q,(distance,sources) in zip(query,found):
            error=np.mean((vectors-q)**2,axis=1);order=np.lexsort((rows[:,2],rows[:,1],rows[:,0],error))[:5]
            np.testing.assert_allclose(distance,error[order],atol=1e-12)
            np.testing.assert_array_equal(sources,rows[order])
            self.assertNotIn(1,sources[:,0])
        reference=[]
        for anchor in np.sort(np.random.default_rng(573).choice(len(rows),8,replace=False)):
            error=np.mean((vectors-vectors[anchor])**2,axis=1)
            error[self.subjects[rows[:,0]]==self.subjects[rows[anchor,0]]]=np.inf
            reference.append(error.min())
        self.assertAlmostEqual(calibration['limit'],max(float(np.quantile(reference,.95)),1e-5),12)
        self.assertEqual(calibration['candidate_count'],len(rows))

    def test_chunking_and_repeat_queries_preserve_results(self):
        _,vectors=self.brute(3);query=vectors[[2,7,2]]+.015
        small=self.index(2);large=self.index(1000)
        a,_=small.search('group',3,query);b,_=large.search('group',3,query)
        repeated,_=small.search('group',3,query)
        for x,y,z in zip(a,b,repeated):
            np.testing.assert_allclose(x[0],y[0],atol=1e-12)
            np.testing.assert_array_equal(x[1],y[1])
            np.testing.assert_array_equal(x[1],z[1])

    def test_persistent_calibration_is_exact_and_invalidates_on_fitting_change(self):
        _,vectors=self.brute(3)
        with tempfile.TemporaryDirectory() as directory:
            def build(raw):
                return PairWindowIndex(raw,self.train,self.subjects,{'group':[0,1]},np.zeros(3),np.ones(3),top_k=5,anchors=8,chunk_size=7,calibration_cache_dir=directory)
            first=build(self.raw);a,ca=first.search('group',3,vectors[[3]])
            second=build(self.raw.copy());b,cb=second.search('group',3,vectors[[3]])
            self.assertEqual(ca,cb);np.testing.assert_allclose(a[0][0],b[0][0],atol=1e-12)
            held_out=self.raw.copy();held_out[1]+=100
            self.assertEqual(build(held_out).fingerprint,first.fingerprint)
            changed=self.raw.copy();changed[2,0,0]+=.1
            self.assertNotEqual(build(changed).fingerprint,first.fingerprint)


if __name__=='__main__':unittest.main()

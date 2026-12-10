"""CPU tests for stress candidate selection, provenance and fallback rules."""
import unittest

import numpy as np

from .validate_winners import candidate_plan,normalize_stress,should_run,stress_winners


def measured(phase,batch,cp,speed,memory,status='ok'):
    return {'phase':phase,'microbatch':batch,'checkpointing':cp,
            'samples_per_second':speed,'peak_reserved_gib':memory,'status':status}


class StressValidationTests(unittest.TestCase):
    def benchmark(self):
        return {'results':[
            measured('align',8,False,12,32),measured('align',16,False,11,56),
            measured('align',4,False,10,20),measured('align',4,True,8,12),
            measured('classify',8,True,3,30),measured('classify',4,True,2.9,20),
            measured('classify',16,True,2.8,50),measured('classify',4,False,0,80,'oom')]}

    def test_align_validates_winner_without_wasting_close_larger_case(self):
        plan=candidate_plan(self.benchmark(),'align')
        self.assertEqual(plan[0]['microbatch'],8)
        safe=[dict(plan[0],status='ok')]
        self.assertTrue(all(not should_run(c,safe) for c in plan[1:]))
        failed=[dict(plan[0],status='oom')]
        self.assertTrue(should_run(plan[1],failed))
        self.assertEqual(plan[1]['microbatch'],4)

    def test_classification_probes_off2_then_off1_only_when_needed(self):
        plan=candidate_plan(self.benchmark(),'classify')
        self.assertEqual((plan[0]['microbatch'],plan[0]['checkpointing']),(8,True))
        self.assertEqual((plan[1]['microbatch'],plan[1]['checkpointing']),(2,False))
        self.assertEqual((plan[2]['microbatch'],plan[2]['checkpointing']),(1,False))
        self.assertFalse(should_run(plan[2],[dict(plan[1],status='ok')]))
        self.assertTrue(should_run(plan[2],[dict(plan[1],status='oom')]))
        self.assertTrue(should_run(plan[2],[dict(plan[1],status='over_memory_limit')]))
        self.assertTrue(any(c['reason']=='close checkpoint-on runner-up' for c in plan))
        self.assertEqual(len(candidate_plan(self.benchmark(),'classify',max_candidates=2)),2)

    def test_cannot_select_failed_or_memory_unsafe_benchmark_case(self):
        bench={'results':[measured('align',4,False,10,71),measured('align',8,False,20,20,'oom')]}
        with self.assertRaises(ValueError):
            candidate_plan(bench,'align')

    def test_normalize_actual_train_records_and_missing_mask(self):
        row={'split':'train','clip_id':'clip','values':[[1,None],[2,3]],
             'channel_indices':[0,1],'question':'Trend?','answer':'Increasing.'}
        payload={'align':[dict(row) for _ in range(32)]}
        rows=normalize_stress(payload,'align',[f'c{i}' for i in range(61)])
        self.assertTrue(np.isnan(rows[0]['values'][0,1]))
        self.assertFalse(rows[0]['valid'][0,1])
        self.assertEqual(len(rows),32)
        payload['align'][0]['split']='val'
        with self.assertRaisesRegex(ValueError,'TRAIN'):
            normalize_stress(payload,'align',[f'c{i}' for i in range(61)])
        with self.assertRaises(ValueError):
            normalize_stress({'align':[]},'align',[f'c{i}' for i in range(61)])

    def test_stable_safe_stress_winner_preferred_and_oom_excluded(self):
        def result(batch,rate,stable=True,status='ok'):
            return {'phase':'classify','microbatch':batch,'grad_accum':32//batch,
                'checkpointing':batch>2,'samples_per_second':rate,'median_samples_per_second':rate,
                'peak_reserved_gib':25.,'peak_allocated_gib':22.,'timing_cv':.1 if stable else .5,
                'timing_stable':stable,'status':status}
        winners=stress_winners([result(8,10,False),result(2,8),result(1,20,status='oom')])
        self.assertEqual(winners['classify']['microbatch'],2)
        provisional=stress_winners([result(8,10,False)])
        self.assertFalse(provisional['classify']['timing_stable'])


if __name__=='__main__':
    unittest.main()

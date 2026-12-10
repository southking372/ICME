import unittest,tempfile,json
from unittest import mock
from pathlib import Path
from .joint_train import make_jobs,digest,summary

class JobTests(unittest.TestCase):
 def test_transient_missing_result_does_not_abort_monitor(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);missing=root/'active_fit'/'result.json'
   with mock.patch.object(Path,'glob',return_value=iter([missing])):
    r=summary(root)
   self.assertEqual(r['completed'],0)
   self.assertEqual(len(r['temporarily_unreadable']),1)
   self.assertTrue((root/'summary.json').exists())
 def test_search_size_and_unique_native_baselines(self):
  jobs=make_jobs();self.assertEqual(len(jobs),750)
  self.assertEqual(len({j['id'] for j in jobs}),750)
  self.assertEqual(sum(j['arm']=='skeleton' for j in jobs),30)
  self.assertEqual(sum(j['arm']=='skeleton_cnn' for j in jobs),360)
  self.assertEqual(sum(j['arm']=='skeleton_cnn_qwen' for j in jobs),360)
  self.assertEqual({j['seed'] for j in jobs},set(range(42,47)))
 def test_manifest_hash_ignores_dictionary_order(self):
  self.assertEqual(digest({'a':1,'b':2}),digest({'b':2,'a':1}))
  self.assertNotEqual(digest({'a':1}),digest({'a':2}))
 def test_validation_selection_and_test_oracle_remain_separate(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp)
   for config,val,test in [('a',.8,.3),('b',.7,.9)]:
    for seed in range(42,47):
     folder=root/f'{config}_{seed}';folder.mkdir()
     metric=dict(macro_f1=test,accuracy=test)
     row=dict(complete=True,job=dict(dataset='berd',bone='region-aware',arm='skeleton_cnn',config=dict(name=config),seed=seed),val_selected_validation=dict(macro_f1=val),val_selected_test=metric,test_peak=metric,final_epoch_test=metric,test_peak_epoch=2)
     (folder/'result.json').write_text(json.dumps(row))
   r=summary(root);key='berd/region-aware/skeleton_cnn'
   self.assertEqual(r['validation_selected_configuration'][key][0],key+'/a')
   self.assertEqual(r['select_on_test'][key]['job']['config']['name'],'b')
   self.assertEqual(r['groups'][key+'/a']['n'],5)
if __name__=='__main__':unittest.main()

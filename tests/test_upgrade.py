"""Regressions for evidence integrity and the timestamp-block migration."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import test_workflow
from synthetic_demo import approve, call
from core import Stop, read, sha, write
from kaggle import main
from lifecycle import project_lock
from modeling import validate_submission
import native


class UpgradeTests(unittest.TestCase):
    setUp = test_workflow.WorkflowTests.setUp
    prepared = test_workflow.WorkflowTests.prepared

    def interpreted(self, p, name, decision='keep'):
        call(p,'analyze','--id',name)
        call(p,'interpret','--id',name,'--interpretation','Inspected synthetic folds and failure cases','--decision',decision)

    def ready(self, strategy=None):
        p = self.prepared(strategy=strategy)
        call(p,'baseline','--id','base')
        self.interpreted(p,'base')
        approve(p,'H3')
        approve(p,'H4')
        return p

    def test_binary_random_study_preserves_original_fold_identity(self):
        p = self.ready(strategy='random')
        call(p,'stability','--id','study','--models','base','--seeds','42','7','--group-column','group')
        study = p/'validation_studies/study'
        self.assertEqual(read(study/'folds_seed_42.json')['folds'],read(p/'validation_folds.json')['folds'])
        oof = pd.read_csv(p/'experiments/base/oof.csv')
        np.testing.assert_allclose(np.load(study/'base_seed_42_oof.npy'),oof.prediction)
        self.assertEqual(read(study/'group_folds.json')['excluded_model_column'],'group')

    def test_stale_feature_approval_and_rejected_h7_stop(self):
        p = self.ready()
        hook = p/'features.py'
        hook.write_text('def build(frame, variant):\n    return frame\n')
        plan = p/'plan.json'
        write(plan,{'kind':'experiment',**dict.fromkeys(['hypothesis','changes','expected_gain','cost','risk','why_now'],'Synthetic controlled contrast'),
                    'config':{'regularization':.25,'feature_module':str(hook)}})
        def approve_plan():
            call(p,'approve-plan','--plan',plan,'--by','TEST','--evidence','Approve controlled fixture','--simulated')
        approve_plan()
        hook.write_text('def build(frame, variant):\n    return frame.assign(new_feature=frame.z + 1)\n')
        call(p,'experiment','--id','unreviewed','--plan',plan,expect=2)
        self.assertFalse((p/'experiments/unreviewed').exists())
        approve_plan()
        call(p,'experiment','--id','selected','--plan',plan)
        self.interpreted(p,'selected')
        call(p,'submit','--action','prepare','--experiment','selected')
        approve(p,'H7')
        self.interpreted(p,'selected','reject')
        call(p,'submit','--action','export',expect=2)
        self.assertFalse(list(p.glob('submission-approved-*.csv')))

    def test_failed_replay_and_receipt_collision_leave_no_csv(self):
        p = self.ready()
        destination = p/'replayed.csv'
        receipt = destination.with_suffix('.receipt.json')
        with patch('inference.predict_values',side_effect=lambda _,frame,*args: np.full(len(frame),.04)):
            call(p,'predict','--id','base','--output',destination,expect=2)
        self.assertFalse(destination.exists() or receipt.exists())
        receipt.write_text('keep existing bytes')
        call(p,'predict','--id','base','--output',destination,expect=2)
        self.assertFalse(destination.exists())
        self.assertEqual(receipt.read_text(),'keep existing bytes')
        record_path = p/'experiments/base/record.json'
        record = read(record_path)
        del record['artifacts']['fold_0.joblib']
        write(record_path,record)
        with patch('inference.joblib.load') as loader:
            call(p,'predict','--id','base','--output',p/'another.csv',expect=2)
            loader.assert_not_called()

    def test_submission_strict_id_rows_columns_and_value_domains(self):
        test, sample, submission = (self.base/name for name in ('test.csv','sample.csv','submission.csv'))
        test.write_text('id,x\n001,9\nNA,0\n'); sample.write_text('id,target\nNA,0\n001,0\n')
        c = {'task':'regression','metric':'rmsle','id_column':'id','prediction_column':'target',
             'files':{'test':str(test),'sample_submission':str(sample)}}
        submission.write_text('id,target\nNA,0\n001,1\n')
        self.assertEqual(validate_submission(c,submission)['rows'],2)
        for bad in ('id,target\n001,1\nNA,0\n','target,id\n0,NA\n1,001\n','id,target\nextra,NA,0\nextra,001,1\n',
                    'id,target\nNA,-1\n001,1\n','id,target\nNA,NaN\n001,1\n','id,target,target\nNA,0,0\n001,1,1\n'):
            submission.write_text(bad)
            with self.subTest(bad=bad), self.assertRaises(Stop):
                validate_submission(c,submission)
        submission.write_text('id,target\nNA,0\n001,1\n')
        with self.assertRaisesRegex(Stop,'strictly positive'):
            validate_submission({**c,'metric':'rmse_log'},submission)
        with self.assertRaisesRegex(Stop,'explicit class set'):
            validate_submission({**c,'task':'multiclass','metric':'accuracy'},submission,[1,2])
        with self.assertRaisesRegex(Stop,'explicit test ID'):
            validate_submission(c,submission,row_number_ids=True)
        test.write_text('id,x\n001,9\nNA,0,extra\n')
        with self.assertRaisesRegex(Stop,'has the wrong field count'):
            validate_submission(c,submission)
        test.write_text('pixel0,pixel1\n0,9\n1,2\n')
        sample.write_text('id,target\n1,0\n2,0\n')
        submission.write_text('id,target\n1,0\n2,9\n')
        self.assertEqual(validate_submission({**c,'task':'multiclass','metric':'accuracy'},submission,list(range(10)),True)['rows'],2)

    def test_timestamp_blocks_gap_and_label_as_time_stop(self):
        from modeling import splits
        n = 36
        train = pd.DataFrame({'stamp':np.repeat(pd.date_range('2024-01-01',periods=12),3),
                              'x':np.arange(n),'y':np.arange(n)+2})
        v = {'strategy':'temporal','folds':2,'time_column':'stamp','time_split_unit':'timestamp','test_size':3,'gap':1}
        c = {'task':'regression','target':'y'}
        for a,b in splits(train,c,v,['x']):
            self.assertEqual(len(b),9)
            self.assertEqual(train.stamp.iloc[b].nunique(),3)
            self.assertEqual((train.stamp.iloc[b].min()-train.stamp.iloc[a].max()).days,2)
        with self.assertRaisesRegex(Stop,'prediction target'):
            splits(train,c,{**v,'time_column':'y'},['x'])
        with self.assertRaisesRegex(Stop,'tied timestamps'):
            splits(train,c,{**v,'time_split_unit':'row','test_size':4},['x'])

    def test_lock_applies_to_equals_syntax_and_dependency_failure_leaves_no_project(self):
        p = self.prepared()
        initial = sha(p/'state.json')
        with project_lock(p):
            self.assertEqual(main(['alert',f'--project={p}','--reason','blocked writer']),2)
        self.assertEqual(sha(p/'state.json'),initial)
        missing = self.base/'missing-deps'
        with patch('kaggle.importlib.import_module',side_effect=ModuleNotFoundError), contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(main(['init','--project',str(missing)]),2)
        self.assertIn('Dependency numpy unavailable',errors.getvalue())
        self.assertFalse(missing.exists())

    def test_doctor_marks_interrupted_study_and_preserves_orphan(self):
        p = self.prepared()
        abandoned = p/'validation_studies/abandoned'
        abandoned.mkdir(parents=True)
        write(abandoned/'record.json',{'status':'running'})
        (p/'experiments/orphan').mkdir()
        call(p,'doctor','--recover')
        self.assertEqual(read(abandoned/'record.json')['status'],'interrupted')
        self.assertTrue((p/'experiments/orphan').is_dir())

    def test_remote_pin_status_and_fetch_mock_client(self):
        p = self.prepared()
        calls = []
        kernel = 'owner/example/7'
        def client(args, **kwargs):
            calls.append(args)
            if '--version' in args:
                return subprocess.CompletedProcess(args,0,'Kaggle CLI 2.2.5','')
            if '--help' in args:
                return subprocess.CompletedProcess(args,0,'--file-pattern','')
            if 'status' in args:
                return subprocess.CompletedProcess(args,0,f'{kernel} has status "KernelWorkerStatus.COMPLETE"\nFailure message: SHOULD_NEVER_PERSIST','')
            target = Path(args[args.index('-p')+1])
            (target/'metrics.json').write_text('{"value": 1}')
            (target/'example.log').write_text('SHOULD_NEVER_PERSIST')
            return subprocess.CompletedProcess(args,0,'SHOULD_NEVER_PERSIST','')
        with patch('native.shutil.which',return_value='/test/kaggle'), patch('native.subprocess.run',side_effect=client):
            with self.assertRaisesRegex(Stop,'pinned'):
                native.remote(p,'status','owner/example')
            receipt = native.remote(p,'fetch',kernel,'run7','metrics.json')
            with self.assertRaisesRegex(Stop,'already exists'):
                native.remote(p,'fetch',kernel,'run7','metrics.json')
        output = p/'remote_outputs/run7'
        self.assertEqual(receipt['sha256'],sha(output/'metrics.json'))
        self.assertEqual({path.name for path in output.iterdir()},{'metrics.json','receipt.json'})
        self.assertNotIn('SHOULD_NEVER_PERSIST',json.dumps(receipt))
        self.assertEqual(sum('--file-pattern' in line for line in calls),1)
        def timeout_download(args, **kwargs):
            if 'output' in args and '--help' not in args:
                raise subprocess.TimeoutExpired(args, 45)
            return client(args, **kwargs)
        with patch('native.shutil.which',return_value='/test/kaggle'), patch('native.subprocess.run',side_effect=timeout_download):
            with self.assertRaisesRegex(Stop,'timeout'):
                native.remote(p,'fetch',kernel,'run8','metrics.json')
        self.assertFalse((p/'remote_outputs/run8').exists())

    def test_recon_pagination_keeps_prior_evidence_and_drops_page_token(self):
        p = self.prepared()
        original = {'complete':True,'slug':'titanic','source':'prior' }
        write(p/'reconnaissance.json',original)
        def client(args, **kwargs):
            text = 'evaluation html'
            if 'files' in args:
                text = 'Next Page Token = SHOULD_NEVER_PERSIST\nname\ntrain.csv\n'
            elif '--help' in args:
                text = 'files pages {list,create} --page-name --content'
            return subprocess.CompletedProcess(args,0,text,'')
        with patch('native.shutil.which',return_value='/test/kaggle'), patch('native.subprocess.run',side_effect=client):
            evidence = native.recon(p,'titanic')
        self.assertFalse(evidence['inventory_complete'])
        self.assertFalse(evidence['complete'])
        self.assertNotIn('SHOULD_NEVER_PERSIST',json.dumps(evidence))
        self.assertEqual(read(p/'reconnaissance.json'),original)
        self.assertEqual(read(p/'reconnaissance-attempt.json'),evidence)

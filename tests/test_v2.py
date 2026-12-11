"""V2 behavioral regressions; all datasets/approvals here are isolated test fixtures."""
import json
import os
import signal
import subprocess
import time
from unittest.mock import patch
import test_workflow
from test_workflow import ROOT
from synthetic_demo import fixture,call,approve,validation
from core import read,write,sha,Stop,context
from pathlib import Path
import numpy as np
import pandas as pd
import unittest
import modeling
import lifecycle
import knowledge

class V2Tests(unittest.TestCase):
    setUp = test_workflow.WorkflowTests.setUp
    prepared = test_workflow.WorkflowTests.prepared
    def interpreted(self,p,name='base'):
        call(p,'baseline','--id',name)
        call(p,'analyze','--id',name)
        call(p,'interpret','--id',name,'--interpretation','Synthetic fold variance and OOF examples checked; no generalization claim.','--decision','keep')
        return name

    def plan(self,p,reg=.25,**extra):
        plan={'kind':'experiment',**{k:'Controlled synthetic evidence for '+k for k in ['hypothesis','changes','expected_gain','cost','risk','why_now']},'config':{'regularization':reg},**extra}
        f=p.parent/'plan.json';write(f,plan)
        call(p,'approve-plan','--plan',f,'--by','SYNTHETIC TEST','--evidence','Test-only approval','--simulated')
        return f

    def test_h3_uninterpreted_and_obsolete_block(self):
        p=self.prepared();call(p,'baseline','--id','base')
        call(p,'approve','--gate','H3','--by','test','--evidence','premature','--simulated',expect=2)
        call(p,'analyze','--id','base');call(p,'interpret','--id','base','--interpretation','Test evidence','--decision','keep');approve(p,'H3')
        v=read(p/'validation.json');v['seed']=123;write(p.parent/'changed.json',v)
        call(p,'validation','--config',p.parent/'changed.json');approve(p,'H2')
        call(p,'approve','--gate','H3','--by','test','--evidence','old baseline','--simulated',expect=2)

    def test_duplicate_compute_and_approved_rerun(self):
        p=self.prepared();self.interpreted(p);approve(p,'H3');approve(p,'H4')
        f=self.plan(p);call(p,'experiment','--id','one','--plan',f)
        f=self.plan(p,hypothesis='Different words, identical computation')
        call(p,'experiment','--id','duplicate','--plan',f,expect=2)
        self.assertFalse((p/'experiments/duplicate').exists())
        f=self.plan(p,rerun_reason='Test reproducibility of identical compute')
        call(p,'experiment','--id','repeat','--plan',f)
        self.assertEqual(read(p/'experiments/one/record.json')['cv_mean'],read(p/'experiments/repeat/record.json')['cv_mean'])

    def test_keyboard_interrupt_preserves_fold_and_resumes(self):
        p=self.prepared();original=modeling.pipeline;count=0
        def fail_second(*args):
            nonlocal count
            count+=1
            if count==2: raise KeyboardInterrupt('test interrupt')
            return original(*args)
        with patch('modeling.pipeline',side_effect=fail_second):
            with self.assertRaises(KeyboardInterrupt):call(p,'baseline','--id','interrupted')
        out=p/'experiments/interrupted';before=sha(out/'fold_0.joblib')
        self.assertEqual(read(out/'record.json')['status'],'interrupted')
        call(p,'resume','--id','interrupted',expect=2)
        approve(p,'H5')
        with patch('modeling.pipeline',wraps=original) as runner:call(p,'resume','--id','interrupted')
        self.assertEqual(runner.call_count,2);self.assertEqual(before,sha(out/'fold_0.joblib'))
        r=read(out/'record.json');self.assertEqual(len(r['attempts']),2);self.assertEqual(r['status'],'completed')

    def test_sigkill_doctor_recovers_abandoned_run(self):
        p=self.prepared();marker=p.parent/'ready'
        code="import sys,time;sys.path.insert(0,sys.argv[1]);import modeling;from kaggle import main;from pathlib import Path\ndef pause(*a):\n Path(sys.argv[3]).write_text('ready');time.sleep(30)\nmodeling.pipeline=pause\nmain(['baseline','--project',sys.argv[2],'--id','killed'])"
        proc=subprocess.Popen([__import__('sys').executable,'-c',code,str(ROOT/'skills/kaggle-competition/scripts'),str(p),str(marker)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            deadline=time.monotonic()+12
            while not marker.exists() and proc.poll() is None and time.monotonic()<deadline:time.sleep(.05)
            self.assertTrue(marker.exists(),'child never reached training')
            # Concurrent writer must stop while child holds lock.
            call(p,'alert','--reason','concurrent mutation',expect=2)
            proc.kill();proc.wait(timeout=5)
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
        self.assertEqual(read(p/'experiments/killed/record.json')['status'],'running')
        call(p,'doctor','--recover');approve(p,'H5');call(p,'resume','--id','killed')
        self.assertEqual(read(p/'experiments/killed/record.json')['status'],'completed')

    def test_oom_and_corrupt_checkpoint(self):
        p=self.prepared();original=modeling.pipeline;count=0
        def oom(*args):
            nonlocal count
            count+=1
            if count==2:raise MemoryError('injected OOM; not real resource exhaustion')
            return original(*args)
        with patch('modeling.pipeline',side_effect=oom):call(p,'baseline','--id','oom',expect=2)
        out=p/'experiments/oom';self.assertEqual(read(out/'record.json')['status'],'failed')
        f=out/'fold_0_predictions.npz';f.write_bytes(b'corrupt')
        issues=lifecycle.doctor(p)['issues'];self.assertTrue(issues)
        approve(p,'H5');call(p,'resume','--id','oom',expect=2)
        self.assertEqual(read(out/'record.json')['status'],'failed')

    def test_status_is_read_only_no_dataset_hash_and_audit_keeps_stage(self):
        p=self.prepared();self.interpreted(p);before=(p/'state.json').read_bytes()
        with patch('core.sha',side_effect=AssertionError('No full dataset hashes for status')):info=lifecycle.status(p)
        self.assertEqual(before,(p/'state.json').read_bytes());self.assertEqual(info['best_experiment'],'base')
        stage=read(p/'state.json')['stage'];call(p,'audit');self.assertEqual(stage,read(p/'state.json')['stage'])
        hard=pd.read_csv(p/'analysis/base/hard_samples.csv',dtype={'id':str});self.assertTrue(hard.id.str.len().eq(5).all())

    def test_null_rule_export_blocks(self):
        p=self.prepared();c=read(p/'competition.json');c['rules']['licensing']['value']=None;write(p/'competition.json',c)
        approve(p,'H1');approve(p,'H2');self.interpreted(p);approve(p,'H3')
        call(p,'submit','--action','prepare','--experiment','base');approve(p,'H7');call(p,'submit','--action','export',expect=2)
        self.assertFalse(list(p.glob('submission-approved-*')))

    def test_bad_persisted_fold_blocks_h2(self):
        p=self.prepared();asset=read(p/'validation_folds.json');asset['folds'][0]['valid']=asset['folds'][0]['train'];write(p/'validation_folds.json',asset)
        call(p,'approve','--gate','H2','--by','test','--evidence','bad fold','--simulated',expect=2)

    def test_cv_lb_divergence_alert(self):
        p=self.prepared();self.interpreted(p);approve(p,'H3');approve(p,'H4')
        for name,reg in [('a',.1),('b',10.)]:f=self.plan(p,reg);call(p,'experiment','--id',name,'--plan',f)
        rs=sorted([read(p/'experiments'/n/'record.json') for n in ['base','a','b']],key=lambda r:r['cv_mean'])
        self.assertEqual(len({r['cv_mean'] for r in rs}),3)
        for i,r in enumerate(rs):call(p,'lb','--id',r['experiment_id'],'--score',str(.9-i*.1),'--reference','SIMULATED external observation, no Kaggle upload')
        self.assertIn('divergences',read(p/'state.json')['alert']['reason'])

    def test_knowledge_never_promotes_single_or_synthetic_project(self):
        p=self.prepared();self.interpreted(p)
        knowledge.update(p,'add',{'id':'k','claim':'Test claim','scope':'Test scope','counterevidence':'Not tested outside fixture','experiment':'base'})
        with self.assertRaises(Stop):knowledge.update(p,'promote',{'id':'k'},'test','test')
        knowledge.update(p,'candidate',{'id':'k','applicability':'Test conditions','falsifier':'Fails other split','regression_check':'Test receipt'})
        with self.assertRaises(Stop):knowledge.update(p,'validate',{'id':'k','project':str(p),'experiment':'base','outcome':'Test only','supports':True})
        self.assertFalse((p/'knowledge_exports').exists())

    def test_knowledge_promotion_contract_requires_two_distinct_evidence_receipts(self):
        # These are explicitly isolated fake project envelopes, NOT real competition evidence.
        projects=[]
        for i in range(2):
            p=fixture(self.base / f'evidence{i}',synthetic=False)
            c=read(p/'competition.json');c['competition']=f'unit-test-only-{i}';write(p/'competition.json',c)
            tr=pd.read_csv(c['files']['train'],dtype={'id':str});tr['z']+=i*.123;tr.to_csv(c['files']['train'],index=False)
            for gate in ['H1']:
                call(p,'approve','--gate',gate,'--by','UNIT TEST','--evidence','Fixture authorization only; not a real user decision')
            validation(p)
            call(p,'approve','--gate','H2','--by','UNIT TEST','--evidence','Fixture authorization only')
            self.interpreted(p)
            write(p/'regression-check.json',{'status':'passed','command':'unit test fixture receipt','result':'Protocol test only; no real cross-competition claim'})
            projects.append(p)
        p=projects[0]
        knowledge.update(p,'add',{'id':'k','claim':'Fixture claim','scope':'Unit test','counterevidence':'No actual cross-competition validation','experiment':'base'})
        knowledge.update(p,'candidate',{'id':'k','applicability':'Test protocol','falsifier':'Test failure','regression_check':'tests/test_v2.py'})
        n={'id':'k','project':str(p),'experiment':'base','outcome':'Fixture success','supports':True,'regression_artifact':'regression-check.json'}
        knowledge.update(p,'validate',n)
        with self.assertRaises(Stop):knowledge.update(p,'validate',n)
        with self.assertRaises(Stop):knowledge.update(p,'promote',{'id':'k'},'UNIT TEST','Test only')
        knowledge.update(p,'validate',{**n,'project':str(projects[1])})
        with self.assertRaises(Stop):knowledge.update(p,'promote',{'id':'k'})
        item=knowledge.update(p,'promote',{'id':'k'},'UNIT TEST','Fixture-only promotion authorization')
        self.assertEqual(item['status'],'reusable');self.assertTrue((p/'knowledge_exports/k.json').exists())

    def test_resume_refuses_changed_environment(self):
        p=self.prepared()
        with patch('modeling.pipeline',side_effect=MemoryError('test')):call(p,'baseline','--id','failed',expect=2)
        approve(p,'H5')
        with patch('lifecycle.environment',return_value={'python':'different'}):call(p,'resume','--id','failed',expect=2)
        self.assertEqual(len(read(p/'experiments/failed/record.json')['attempts']),1)

    def test_explicitly_forbidden_local_training_stops(self):
        p=self.prepared();c=read(p/'competition.json');c['rules']['local_training']['value']='forbidden';write(p/'competition.json',c)
        approve(p,'H1');approve(p,'H2');call(p,'baseline','--id','forbidden',expect=2)
        self.assertFalse((p/'experiments/forbidden').exists())

    def test_schema_migration_preserves_backup_revokes_old_approvals(self):
        p=self.prepared();s=read(p/'state.json');s.pop('schema_version');write(p/'state.json',s)
        call(p,'status',expect=2);call(p,'migrate')
        self.assertEqual(read(p/'state.v1.backup.json'),s);self.assertFalse(read(p/'state.json')['approvals'])

    def test_native_missing_and_timeout_are_explicit(self):
        import native
        p=self.prepared()
        with patch('native.shutil.which',return_value=None):
            with self.assertRaises(Stop):native.recon(p,'titanic')
        def run(args,**kwargs):
            if '--help' in args:return subprocess.CompletedProcess(args,0,'files pages --page-name --content {list,create}','')
            if '--version' in args:return subprocess.CompletedProcess(args,0,'test CLI','')
            raise subprocess.TimeoutExpired(args,45)
        with patch('native.shutil.which',return_value='/test/kaggle'),patch('native.subprocess.run',side_effect=run):result=native.recon(p,'titanic')
        self.assertFalse(result['complete']);self.assertEqual(len(result['results']),4);self.assertTrue(all(r['error'].startswith('timeout') for r in result['results']))
        self.assertEqual(result['results'][1]['args'][:4],['competitions','pages','titanic','list'])

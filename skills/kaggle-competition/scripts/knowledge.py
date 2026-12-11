"""Project knowledge promotion; never edits installed skills or user memory."""
from core import *

def update(root,action,note,by=None,evidence=None):
    p,c,s=project(root)
    path=p/'knowledge.json'; db=read(path) if path.exists() else {'schema_version':1,'items':{}}
    key=safe_id(note['id']); items=db['items']
    if action=='add':
        require(key not in items,'Insight ID already exists')
        for field in ['claim','scope','counterevidence','experiment']:
            require(meaningful(note.get(field)), 'Insight requires '+field)
        from reporting import verified_record
        _,r=verified_record(p,note['experiment'])
        require(r['context']==context(c) and meaningful(r['interpretation']),'Insight needs current interpreted experiment evidence')
        items[key]={**note,'status':'project-specific','origin':c['competition'],'synthetic':c['synthetic'],'evidence':[],'history':[]}
    else:
        require(key in items,'Unknown insight'); item=items[key]
        if action=='candidate':
            require(item['status']=='project-specific','Only project-specific insight becomes candidate')
            for field in ['applicability','falsifier','regression_check']:
                require(meaningful(note.get(field)),'Candidate requires '+field)
            item.update({k:note[k] for k in ['applicability','falsifier','regression_check']}); item['status']='candidate'
        elif action=='validate':
            require(item['status'] in ['candidate','cross-project-validated'],'Candidate required')
            require(meaningful(note.get('outcome')) and note.get('supports') in [True,False],'Validation outcome/support required')
            other=Path(note['project']).resolve(); op,oc,os=project(other)
            from reporting import verified_record
            out,r=verified_record(op,note['experiment'])
            require(r['context']==context(oc) and meaningful(r['interpretation']),'Use interpreted evidence from unchanged project')
            require(not oc['synthetic'] and not item['synthetic'],'Synthetic evidence cannot promote real reusable knowledge')
            competition=oc['competition'].rstrip('/').split('/')[-1]
            require(meaningful(competition) and competition!='synthetic-only','Known real competition identity required')
            require(competition not in [e['competition'] for e in item['evidence']],'Same competition cannot count twice')
            data_identity=digest(files(oc))
            require(data_identity not in [e['data_identity'] for e in item['evidence']], 'Identical dataset cannot count as independent cross-project evidence')
            check_path=(op/note['regression_artifact']).resolve()
            require(check_path.is_relative_to(op),'Regression receipt must stay inside evidence project')
            receipt=read(check_path)
            require(receipt.get('status')=='passed' and meaningful(receipt.get('command')) and meaningful(receipt.get('result')),'A passed regression check receipt is required')
            item['evidence'].append({'data_identity':data_identity,'regression_artifact':str(check_path.relative_to(op)),'regression_sha256':sha(check_path),'competition':competition,'project':str(op),'experiment':note['experiment'],
                'record_sha256':sha(out/'record.json'),'outcome':note['outcome'],'supports':note['supports'],'date':now()})
            item['status']='cross-project-validated' if len(item['evidence'])>=2 and all(e['supports'] for e in item['evidence']) else 'candidate'
        elif action=='promote':
            require(item['status']=='cross-project-validated','Two distinct real competition results required')
            require(meaningful(by) and meaningful(evidence),'Human reviewer and actual decision reference required')
            for e in item['evidence']:
                out=Path(e['project'])/'experiments'/e['experiment']
                require(sha(out/'record.json')==e['record_sha256'],'Evidence changed: reassess candidate')
                from reporting import verified_record
                verified_record(Path(e['project']),e['experiment'])
                ep,ec,es=project(e['project'])
                require(read(out/'record.json')['context']==context(ec),'Cross-project inputs changed; reassess evidence')
                require(sha(ep/e['regression_artifact'])==e['regression_sha256'],'Regression receipt changed')
            item.update(status='reusable',approved_by=by,approval_evidence=evidence)
        else: raise Stop('Unknown knowledge action')
    items[key]['history'].append({'action':action,'date':now(),'by':by,'evidence':evidence})
    write(path,db)
    if items[key]['status']=='reusable':
        write(p/'knowledge_exports'/f'{key}.json',items[key])
    return items[key]

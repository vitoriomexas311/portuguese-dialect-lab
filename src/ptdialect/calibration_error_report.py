"""Post-freeze diagnostics from only three exact selected canonical test reports."""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import numpy as np

from .io import read_committed_json,revision,utcnow,write_json
from .metrics import speaker_weights,detection_metrics,deployed_detection_metrics
from .final_detector_report import validate_row


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arrays(row):
    values=row['predictions'];labels=row['labels'];ids=[v['id_hash'] for v in values]
    if not values or len(ids)!=len(set(ids)) or len(values)!=row['evaluation_clips']:
        raise ValueError('Require unique complete anonymous predictions')
    groups=[v['speaker_hash'] for v in values];truth=np.asarray([labels.index(v['reference']) for v in values])
    p=np.asarray([v['probabilities'] for v in values],dtype=float)
    detection_metrics(truth,p,groups,labels)
    if any(len({values[i]['reference'] for i,g in enumerate(groups) if g==group})!=1 for group in set(groups)):
        raise ValueError('Account has inconsistent supplied label')
    cutoff=row['abstention_threshold']['threshold'];accepted=p.max(axis=1)>=cutoff
    for value,keep,pred in zip(values,accepted,p.argmax(axis=1)):
        if value.get('accepted') is not bool(keep) or value.get('deployed_prediction')!=(labels[int(pred)] if keep else None):
            raise ValueError('Saved deployment decision differs from frozen threshold')
    if row.get('deployed_metrics',{}).get('threshold')!=cutoff:raise ValueError('Stored threshold differs from deployed metrics')
    return truth,p,groups,float(cutoff)


def matching_metrics(saved,actual):
    """Check every numeric/label metric emitted by the original metric function."""
    if isinstance(actual,dict):
        for key,value in actual.items():
            if key not in saved:raise ValueError('Missing saved metric: '+key)
            matching_metrics(saved[key],value)
    elif isinstance(actual,list):
        if not isinstance(saved,list) or len(saved)!=len(actual):raise ValueError('Saved metric sequence differs')
        for a,b in zip(saved,actual):matching_metrics(a,b)
    elif isinstance(actual,(int,float)) and not isinstance(actual,bool):
        if not isinstance(saved,(int,float)) or not math.isclose(saved,actual,rel_tol=0,abs_tol=1e-10):raise ValueError('Saved numeric metric differs')
    elif saved!=actual:raise ValueError('Saved metric metadata differs')


def reliability(y,p,groups):
    confidence=p.max(axis=1);correct=p.argmax(axis=1)==y;w=speaker_weights(groups);rows=[]
    # Fixed equal-width bins, predeclared before reading the selected outcomes.
    for index in range(10):
        low=index/10;high=(index+1)/10
        mask=(confidence>=low)&((confidence<high) if index<9 else (confidence<=high))
        mass=float(w[mask].sum());fraction=mass/float(w.sum())
        accuracy=float(np.average(correct[mask],weights=w[mask])) if mass else None
        mean=float(np.average(confidence[mask],weights=w[mask])) if mass else None
        rows.append(dict(bin=index+1,lower=low,upper=high,clips=int(mask.sum()),account_weight_mass=mass,
            mass_fraction=fraction,mean_confidence=mean,weighted_accuracy=accuracy,
            absolute_gap=abs(accuracy-mean) if mass else None))
    if not math.isclose(sum(r['mass_fraction'] for r in rows),1,abs_tol=1e-12):raise ValueError('Reliability bins must partition all observations')
    return rows,sum(r['mass_fraction']*(r['absolute_gap'] or 0) for r in rows)


def risk_curve(y,p,groups,cutoff):
    confidence=p.max(axis=1);correct=p.argmax(axis=1)==y;w=speaker_weights(groups)
    thresholds=sorted(set([0.,1.01,cutoff]+confidence.tolist()));rows=[]
    for t in thresholds:
        keep=confidence>=t;mass=float(w[keep].sum())
        acc=float(np.average(correct[keep],weights=w[keep])) if mass else None
        rows.append(dict(threshold=float(t),coverage=mass/float(w.sum()),accepted_only_accuracy=acc,
            risk=1-acc if acc is not None else None,all_reference_deployed_accuracy=float(np.average(keep&correct,weights=w)),
            accepted_clips=int(keep.sum()),is_stored_threshold=t==cutoff))
    return rows


def account_errors(y,p,groups,cutoff):
    groups=np.asarray(groups);prediction=p.argmax(axis=1);keep=p.max(axis=1)>=cutoff;rows=[]
    for ordinal,group in enumerate(sorted(set(groups)),1):
        mask=groups==group;correct=(prediction==y)&keep
        rows.append(dict(account_ordinal=ordinal,clips=int(mask.sum()),closed_error_rate=float(np.mean((prediction!=y)[mask])),
            correct_accepted_rate=float(np.mean(correct[mask])),wrong_accepted_rate=float(np.mean((keep&(prediction!=y))[mask])),
            abstention_rate=float(np.mean((~keep)[mask])),deployed_error_rate=float(np.mean((~correct)[mask])),
            accepted_coverage=float(np.mean(keep[mask]))))
    mass=sum(r['deployed_error_rate'] for r in rows);top=math.ceil(len(rows)/4)
    return rows,dict(largest_quarter_account_count=top,largest_quarter_error_share=sum(sorted((r['deployed_error_rate'] for r in rows),reverse=True)[:top])/mass if mass else None,
        definition='Descriptive share of summed account-mean deployment error in the largest ceil(N/4) accounts; abstentions are errors. No inferential or identity claim.')


def summarize(row):
    y,p,groups,cutoff=arrays(row)
    closed=detection_metrics(y,p,groups,row['labels']);deployed=deployed_detection_metrics(y,p,groups,row['labels'],cutoff)
    matching_metrics(row['closed_set_metrics'],closed);matching_metrics(row['deployed_metrics'],deployed)
    if row['metrics']!=row['closed_set_metrics']:raise ValueError('Legacy closed metric differs')
    bins,ece=reliability(y,p,groups)
    curve=risk_curve(y,p,groups,cutoff);accounts,concentration=account_errors(y,p,groups,cutoff)
    return dict(clips=len(y),account_groups=len(set(groups)),labels=row['labels'],stored_threshold=cutoff,
        confidence_status=row['confidence_status'],temperature=row['temperature'],calibration_identity=row['calibration_identity'],
        closed_metrics=closed,deployed_metrics=deployed,reliability_bins=bins,ece_10_bins=ece,legacy_saved_ece_10_bins=closed['ece_10_bins'],
        partition_ece_minus_legacy=ece-closed['ece_10_bins'],
        risk_curve=curve,account_errors=accounts,error_concentration=concentration,
        existing_closed_F1_interval=row.get('confidence_interval'),existing_deployed_F1_interval=row.get('deployed_confidence_interval'),
        no_new_interval=True,no_threshold_fitted=True,no_model_reselection=True)


def generate(config='configs/calibration-error-report.v1.json',output='results/calibration-errors'):
    plan=read_committed_json(config);sources={config:sha(config)};tasks={}
    if plan.get('schema')!='posthoc-frozen-calibration-errors-v1':raise ValueError('Committed posthoc diagnostic protocol required')
    for task,spec in plan['tasks'].items():
        selection_path=spec['selection'];selection=read_committed_json(selection_path);ssha=sha(selection_path);sources[selection_path]=ssha
        # Discover only checkpoint metadata for this exact freeze; do not scan other test-quality reports.
        candidates=subprocess.check_output(['git','ls-files',f'results/checkpoints/finalists-*{ssha[:12]}*.json'],text=True).splitlines()
        checks=[(path,read_committed_json(path)) for path in candidates]
        checks=[(path,value) for path,value in checks if value.get('selection_file')==selection_path and value.get('selection_sha256')==ssha]
        if len(checks)!=1:raise ValueError('Exactly one committed checkpoint for the exact freeze required')
        checkpoint_path,checkpoint=checks[0];sources[checkpoint_path]=sha(checkpoint_path)
        jobs=[job for job in checkpoint['jobs'] if job.get('duration')==10 and job.get('seed')==42 and job.get('method_id')==selection['validation_winner'] and job.get('status')=='finished' and job.get('exit_code')==0]
        if len(jobs)!=1 or len(jobs[0].get('evidence',[]))!=1:raise ValueError('Exactly one completed selected seed42/10 cell required')
        path=jobs[0]['evidence'][0];row=read_committed_json(path)
        if row.get('seed')!=42 or row.get('condition_seconds')!=10 or row.get('method_id')!=selection['validation_winner'] or row.get('selection_freeze')!=selection:
            raise ValueError('Selected report does not exactly match the frozen winner')
        validate_row(row,dict(selection=selection,path=selection_path,sha256=ssha));sources[path]=sha(path)
        result=summarize(row)
        tasks[task]=dict(result,title=spec['title'],evidence=path,evidence_sha256=sha(path),selection=selection_path,selection_sha256=ssha,
            run_id=row['run_id'],method_id=row['method_id'],benchmark_identity=row['benchmark_identity'],benchmark_track=row['benchmark_track'],
            training_digest=row['training_digest'],evaluation_digest=row['evaluation_digest'],labeled_fraction=row['labeled_fraction'])
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    report=dict(schema='posthoc-calibration-error-report-v1',created_at=utcnow(),generator_commit=revision(),generator_sha256=sha(__file__),
        metric_source_sha256=sha(Path(__file__).with_name('metrics.py')),sources=sources,tasks=tasks,
        scope='Exploratory posthoc diagnostic AFTER selection freezes; selected canonical seed42/10 reports only. No recalibration, threshold fitting, model selection, new training or predictions.',
        weighting='Each clip receives 1/account_clip_count from the original full test cohort. Every account sums to 1. Macro-F1 additionally averages per-class F1; reliability/risk are account-weighted accuracy diagnostics.',
        restrictions=['No threshold recommendation or optimized operating point.','Small contributor-account proxies; no verified unique-person/worldwide scope.','Existing F1 intervals are conditional on this fixed cohort/frozen recipe; no reliability/risk/account uncertainty intervals invented.','Related source pools/tasks are not independent replications; no pooling.','No audio/text/manifests/models/artifacts opened.'])
    write_json(output/'source-tables.json',report)
    for filename,key in [('reliability.csv','reliability_bins'),('risk-coverage.csv','risk_curve'),('account-errors.csv','account_errors')]:
        rows=[dict(task=task,method_id=value['method_id'],evidence=value['evidence'],evidence_sha256=value['evidence_sha256'],**row) for task,value in tasks.items() for row in value[key]]
        with (output/filename).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    render(report,output);markdown(report,output);return report


def render(report,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
    def save(fig,name):
        for extension in ('png','svg'):
            path=output/f'{name}.{extension}';fig.savefig(path,dpi=180,bbox_inches='tight')
            if extension=='svg':path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
        plt.close(fig)
    for kind in ('reliability','risk-coverage','account-errors'):
        fig,axes=plt.subplots(1,3,figsize=(14,5.4))
        for axis,(task,value) in zip(axes,report['tasks'].items()):
            title=f"{value['title']} · {value['method_id']}\n{value['clips']} clips / {value['account_groups']} account groups"
            if kind=='reliability':
                rows=[r for r in value['reliability_bins'] if r['clips']];axis.plot([0,1],[0,1],'--',color='#888888',lw=1)
                axis.scatter([r['mean_confidence'] for r in rows],[r['weighted_accuracy'] for r in rows],s=[30+550*r['mass_fraction'] for r in rows],color='#2166AC',edgecolor='white')
                for r in rows:axis.annotate((f"{100*r['mass_fraction']:.0f}%" if r['mass_fraction']>=.005 else '<1%'),(r['mean_confidence'],r['weighted_accuracy']),xytext=(5,5),textcoords='offset points',fontsize=8)
                axis.set(xlim=(-.04,1.04),ylim=(-.04,1.08),xlabel='Mean maximum class probability',ylabel='Account-weighted accuracy',title=title)
                axis.text(.04,.94,f"Fixed 10-bin ECE {value['ece_10_bins']:.3f}",transform=axis.transAxes,va='top',fontsize=9)
            elif kind=='risk-coverage':
                rows=[r for r in value['risk_curve'] if r['risk'] is not None];axis.plot([r['coverage'] for r in rows],[r['risk'] for r in rows],color='#2166AC',lw=1.5)
                stored=next(r for r in rows if r['is_stored_threshold']) if any(r['is_stored_threshold'] for r in rows) else next(r for r in value['risk_curve'] if r['is_stored_threshold'])
                if stored['risk'] is not None:axis.scatter([stored['coverage']],[stored['risk']],marker='*',s=170,color='#B35806',zorder=5)
                else:axis.axvline(stored['coverage'],color='#B35806',ls=':',lw=2)
                axis.set(xlim=(-.04,1.04),ylim=(-.04,1.04),xlabel='Accepted account-weight coverage',ylabel='Risk = 1−accepted-only accuracy',title=title)
                axis.text(.04,.94,f"Stored DEV threshold {value['stored_threshold']:.3f}\nCoverage {stored['coverage']:.3f}\nRisk {stored['risk']:.3f}" if stored['risk'] is not None else f"Stored DEV threshold {value['stored_threshold']:.3f}\nRejects every test clip; risk undefined",transform=axis.transAxes,va='top',fontsize=9,bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
            else:
                rows=value['account_errors'];x=[r['account_ordinal'] for r in rows]
                axis.bar(x,[r['wrong_accepted_rate'] for r in rows],color='#B35806',label='Accepted wrong')
                axis.bar(x,[r['abstention_rate'] for r in rows],bottom=[r['wrong_accepted_rate'] for r in rows],color='#909BA5',label='Abstained')
                axis.axhline(1-value['deployed_metrics']['accuracy'],color='#2166AC',ls='--',lw=1,label='Mean deployed error')
                axis.set(ylim=(0,1.04),xticks=x,xlabel='Anonymous account ordinal (stable hash order)',ylabel='Within-account deployment error fraction',title=title)
                axis.tick_params(axis='x',labelsize=8)
            axis.grid(axis='y',alpha=.2);axis.set_axisbelow(True)
        headers={'reliability':'Post-freeze reliability: 10 fixed bins, every account equally weighted','risk-coverage':'Post-freeze risk/coverage: diagnostic curve, stored DEV threshold only','account-errors':'Post-freeze error concentration: accepted errors and abstentions by account'}
        fig.suptitle(headers[kind],fontsize=14,weight='bold',y=.98)
        captions={'reliability':'Marker size/labels = fraction of total account weight; empty bins omitted. ECE is descriptive, not a calibration guarantee.',
                  'risk-coverage':'★ = stored threshold with defined risk; dotted orange = reject-all coverage (risk undefined). Other points are diagnostic only.',
                  'account-errors':'Account ordinals disclose no original account keys. Every account has equal total weight; abstentions count as errors.'}
        fig.text(.5,.025,captions[kind]+'\nSelected seed42/10s only · small related corpus account proxies · no new intervals, model changes or worldwide claim.',ha='center',fontsize=9)
        if kind=='account-errors':axes[0].legend(loc='upper left',frameon=False,fontsize=8)
        fig.tight_layout(rect=(0,.13,1,.9));save(fig,kind)


def markdown(report,output):
    lines=['# Post-freeze calibration and error diagnostics','',report['scope'],'',
        'This report was declared after the three deployment choices were frozen. It describes their selected canonical seed42/ten-second predictions. It does not choose a new model, temperature, threshold, label budget or data view.','',
        '| Fixed task | Winner | Clips / account groups | Closed F1 | Deployed F1 | Deployed accuracy | Coverage | Partition ECE |','|---|---|---:|---:|---:|---:|---:|---:|']
    for name,value in report['tasks'].items():
        c,d=value['closed_metrics'],value['deployed_metrics'];lines.append(f"| {value['title']} | {value['method_id']} | {value['clips']} / {value['account_groups']} | {c['speaker_balanced_macro_f1']:.4f} | {d['speaker_balanced_macro_f1']:.4f} | {d['accuracy']:.4f} | {d['coverage']:.4f} | {value['ece_10_bins']:.4f} |")
    lines+=['','The stored fine and broad thresholds are 1.01 and accept no test clips. Their accepted-only accuracy is undefined; zero deployed F1/accuracy reflects abstentions on every reference, with the policies unchanged. The national policy retains its stored threshold and accepted coverage.','',
        'Saved closed/deployed weighted accuracy, macro-F1, balanced accuracy, per-class recall, confusion matrices and other original numeric metrics were recomputed from anonymous probabilities using the unchanged original metric implementation and checked to 1e−10. Saved acceptance decisions and the exact stored threshold were also checked.','',
        '![Account-weighted reliability](reliability.png)','','Reliability uses ten predeclared equal-width confidence bins and maximum predicted-class probability. Each original test clip has inverse account clip-count weight; each account contributes total mass 1. The ECE is the bin-mass-weighted absolute confidence/accuracy gap. Bin mass is account weight, not the count of unique accounts in that bin; one account can contribute to several bins. Empty bins are unmeasured, not zero-accuracy bins. Temperature was fitted on DEV and is unchanged. The original saved ECE uses floating np.arange bin bounds, which can omit an exact decimal edge such as 0.6. The partition ECE shown here instead covers every prediction exactly once, while the legacy saved/recomputed ECE and difference are retained. This diagnostic correction changes no original result JSON or selection.','',
        '![Fixed-threshold risk and coverage diagnosis](risk-coverage.png)','','Risk is 1 minus accepted-only account-weighted accuracy, using full-cohort weights restricted to accepted clips. It is undefined when nothing is accepted. Coverage is accepted weight divided by full-cohort weight. The starred point uses the unchanged stored DEV threshold. Other saved-confidence operating points are exploratory diagnostics: no threshold is optimized, selected, recommended or published as a replacement. Overall deployed accuracy/F1 count every abstention as an error, unlike accepted-only accuracy.','',
        '![Anonymous account errors](account-errors.png)','','Bars show each account’s mean accepted-error and abstention fractions. Account ordinals use stable sorted anonymous keys; original keys are not exported again. Contributor accounts are grouping proxies, not verified unique people. The largest-quarter error share below is descriptive, not an estimate of a population subgroup effect. No worse-class claim or causal explanation follows.','',
        '| Task | Largest ceil(N/4) accounts | Share of account-mean deployed error |','|---|---:|---:|']
    for name,value in report['tasks'].items():
        x=value['error_concentration'];share=f"{x['largest_quarter_error_share']:.3f}" if x['largest_quarter_error_share'] is not None else 'Undefined: no errors'
        lines.append(f"| {value['title']} | {x['largest_quarter_account_count']} | {share} |")
    differences={name:v['partition_ece_minus_legacy'] for name,v in report['tasks'].items()}
    lines+=['','Partition-minus-legacy ECE differences on these actual selected reports: '+', '.join(f"{name}={difference:.12g}" for name,difference in differences.items())+'. The synthetic boundary issue is preserved as a limitation of the old implementation; these actual differences determine whether any displayed diagnostic ECE differs.','', '## Scope, intervals and evidence','',
        'These are three different related tasks and trained-label resolutions, not independent confirmations. The five-region task remains exploratory, with sparse per-class accounts; national varieties and two broad regional self-reports do not establish thirty-dialect coverage. Test quality did not select these recipes, but this diagnostic itself is posthoc. Repeated research on DEV, public-corpus pretraining overlap, read speech, corpus self-report and grouping ambiguity remain.','',
        'Existing saved 1000-account-cluster F1 intervals are retained in the JSON as conditional uncertainty for the fixed recipe/cohort, not uncertainty for these reliability bins, curves or individual account bars. No new intervals, p-values, significance, universal calibration or open-set guarantees are computed. Shared data, source conditions and overlapping accounts prevent treating task totals as independent people.','',
        'The [complete source tables](source-tables.json), [reliability CSV](reliability.csv), [risk CSV](risk-coverage.csv), and [account-error CSV](account-errors.csv) pin every selected report and freeze SHA. Exact canonical report selection is via committed checkpoint metadata, then full freeze equality/status/seed42/10s/winner validation; no other test-quality reports are scanned. No audio, text, model artifact, private manifest or new prediction is read/generated.','']
    for name,value in report['tasks'].items():lines.append(f"- {value['title']}: [{value['run_id']}](../../{value['evidence']}); evidence SHA `{value['evidence_sha256']}`, freeze SHA `{value['selection_sha256']}`.")
    lines+=['','```sh','PYTHONPATH=src .venv/bin/python -m ptdialect.calibration_error_report','```','']
    (output/'README.md').write_text('\n'.join(lines))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default='configs/calibration-error-report.v1.json');p.add_argument('--output',default='results/calibration-errors');a=p.parse_args();r=generate(a.config,a.output);print(json.dumps({'selected_reports':len(r['tasks']),'output':a.output,'no_threshold_fitting':True}))

"""Frozen dictionary analysis with explicitly AI-coded reference labels.

Human validation and peer review are separate gates and are never inferred
from successful code execution. Every module can reload the original inputs.
"""
from pathlib import Path
import argparse,csv,datetime,hashlib,io,json,re,sys
ROOT=Path(__file__).resolve().parent
if (ROOT/'vendor').exists():sys.path.insert(0,str(ROOT/'vendor'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis_core import prepare,topic_summary,MODULES,ROOMS,GROUPS,sha

TOPICS=('location','cleanliness','space','host_service')
COLORS=('#176C69','#A6513E')
plt.rcParams.update({'font.family':'Arial','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
 'figure.facecolor':'#FCFAF5','axes.facecolor':'#FCFAF5','text.color':'#233E38','axes.labelcolor':'#233E38','axes.edgecolor':'#A7BDB1'})

def dump(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

def labels_and_evaluation(root):
    frozen=json.loads((root/'labels/frozen_rules.json').read_text(encoding='utf-8'))
    hold=json.loads((root/'labels/heldout_ai_labels.json').read_text(encoding='utf-8'))
    assert hold['frozen_rules_sha256']==sha(root/'labels/frozen_rules.json')
    assert frozen['frozen_utc']<hold['coded_utc']
    evaluations=[];all_records=[]
    dev_ids=set()
    for split in ('development','heldout'):
        raw='topic_development_60.csv' if split=='development' else 'topic_heldout_60_blind.csv'
        reviews=pd.read_csv(root/'audit_inputs'/raw,dtype=str).fillna('')
        labs=json.loads((root/'labels'/f'{split}_ai_labels.json').read_text(encoding='utf-8'))
        if isinstance(labs,dict):labs=labs['labels']
        assert len(reviews)==len(labs)==60
        assert reviews.id.tolist()==[x['id'] for x in labs]
        if split=='development':dev_ids=set(reviews.id)
        else:assert dev_ids.isdisjoint(reviews.id)
        for t in TOPICS:
            truth=np.array([x[t] for x in labs])
            for version,key in (('baseline_0.1','baseline'),('frozen_1.0','patterns')):
                pred=reviews.text.str.contains('|'.join(frozen[key][t]),case=False,regex=True).astype(int).to_numpy()
                tp=int(((pred==1)&(truth==1)).sum());fp=int(((pred==1)&(truth==0)).sum())
                fn=int(((pred==0)&(truth==1)).sum());tn=int(((pred==0)&(truth==0)).sum())
                precision=tp/(tp+fp) if tp+fp else None;recall=tp/(tp+fn) if tp+fn else None
                evaluations.append({'split':split,'topic':t,'dictionary':version,'n':60,'TP':tp,'FP':fp,'FN':fn,'TN':tn,
                  'precision':precision,'recall':recall,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                  'reference':'AI semantic coding; not independent human gold labels'})
                for i,(r,ref,pr) in enumerate(zip(reviews.to_dict('records'),labs,pred)):
                    all_records.append({'split':split,'topic':t,'dictionary':version,'row':i+1,'id':r['id'],'text':r['text'],
                      'AI_reference':int(ref[t]),'prediction':int(pr),'error':int(pr!=ref[t]),'coding_note':ref['note']})
    return pd.DataFrame(evaluations),pd.DataFrame(all_records)

def language_audit(root,priced):
    raw=pd.read_csv(root/'audit_inputs/language_audit_100_blind.csv',dtype=str).fillna('')
    key=pd.read_csv(root/'audit_inputs/language_sampling_key_do_not_open_before_labels.csv',dtype=str)
    labs=json.loads((root/'labels/language_ai_labels.json').read_text(encoding='utf-8'))['labels']
    assert raw.id.tolist()==[x['id'] for x in labs]
    audit=raw[['id','listing_id','text']].merge(pd.DataFrame(labs).drop(columns=['row']),on='id',validate='one_to_one')
    audit=audit.merge(key[['id','audit_stratum']],on='id',validate='one_to_one')
    audit=audit.merge(priced[['id','language','language_score','alpha_tokens','english_screen']],on='id',validate='one_to_one',suffixes=('_AI','_model'))
    rows=[]
    strata=np.select([priced.alpha_tokens.lt(3),priced.language.eq('en')&priced.language_score.lt(.8),priced.english_screen],['short','english_low_score','retained_english'],default='other_language')
    for label,g in audit.groupby('audit_stratum',sort=False):
        rows.append({'stratum':label,'pool_n':int((strata==label).sum()),'audit_n':len(g),'AI_English_n':int(g.english_reference.sum()),
         'model_retained_n':int(g.english_screen.sum()),'uncertain_AI_n':int(g.uncertain.sum()),
         'interpretation':'Stratified audit, AI reference only. Do not report the unweighted overall accuracy as a population estimate.'})
    return audit,pd.DataFrame(rows)

def draw_topic(folder,module,metrics,evaluation):
    topic=MODULES[module][3]
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.6),sharey=True)
    for ax,room,color in zip(axes,ROOMS,COLORS):
        d=metrics[metrics.room_type.eq(room)].set_index('price_group').loc[GROUPS]
        y=d.value.to_numpy();ax.errorbar(np.arange(3),y,yerr=[y-d.ci_low.to_numpy(),d.ci_high.to_numpy()-y],fmt='o',capsize=5,color=color,markersize=7,linewidth=1.8)
        for i,v in enumerate(y):ax.annotate(f'{v:.1f}',(i,v),xytext=(0,13),textcoords='offset points',ha='center',fontsize=10)
        ax.set_xticks(range(3),GROUPS);ax.set_ylim(0,100);ax.set_title(room);ax.set_xlabel('Advertised price group');ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Mean listing review-mention proportion (%)')
    fig.suptitle(MODULES[module][0]+' mentions across price groups',fontsize=16)
    fig.text(.5,.016,'Frozen dictionary 1.0. 95% listing-bootstrap intervals: 1,000 resamples, seed 42. AI audit only; human label-level agreement not recomputed.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.06,1,.91]);fig.savefig(folder/'01_topic_comparison.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9.5,4.7))
    for i,(version,label,color) in enumerate([('baseline_0.1','Baseline 0.1',COLORS[1]),('frozen_1.0','Frozen 1.0',COLORS[0])]):
        e=evaluation[(evaluation.topic==topic)&(evaluation.split=='heldout')&(evaluation.dictionary==version)].iloc[0]
        bars=ax.bar(np.arange(2)+(i-.5)*.34,[e.precision*100,e.recall*100],width=.31,label=label,color=color)
        ax.bar_label(bars,fmt='%.1f%%',padding=4)
    ax.set_xticks([0,1],['Precision','Recall']);ax.set_ylim(0,115);ax.set_yticks([0,20,40,60,80,100]);ax.set_ylabel('Against AI semantic reference (%)');ax.legend(frameon=False);ax.set_title('Separate held-out set: 60 reviews');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.text(.5,.015,'Same AI system supplied reference coding and dictionary revision. This is not independent human validation.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.055,1,1]);fig.savefig(folder/'02_AI_audit.png',dpi=170);plt.close(fig)

def context_csv(summary,groups,module):
    rows=[]
    measures=[('n_listings','listings'),('n_reviews','reviews'),('median_price_hkd','HKD')] if module=='M03' else [('coverage_6m_pct','percent'),('median_reviews_per_listing','reviews per listing'),('median_review_tokens','alphabetic tokens per review')]
    for r in groups.to_dict('records'):
        for metric,unit in measures:rows.append({'module_id':module,'room_type':r['room_type'],'price_group':r['price_group'],'metric':metric,'value':r[metric],'unit':unit,'n_listings':r['n_listings'],'n_reviews':r['n_reviews'],'window':'2025-06-28/2026-06-27' if metric!='coverage_6m_pct' else '2025-12-28/2026-06-27; fixed 12-month cohort'})
    return pd.DataFrame(rows)

def draw_context(folder,module,summary,groups,language):
    fig,ax=plt.subplots(figsize=(10,5))
    for i,(room,color) in enumerate(zip(ROOMS,COLORS)):
        g=groups[groups.room_type.eq(room)].set_index('price_group').loc[GROUPS]
        vals=g.n_listings if module=='M03' else g.coverage_6m_pct
        b=ax.bar(np.arange(3)+(i-.5)*.34,vals,width=.31,label=room,color=color);ax.bar_label(b,fmt='%.0f' if module=='M03' else '%.1f%%',padding=4)
    ax.set_xticks(range(3),GROUPS);ax.set_xlabel('Advertised price group');ax.set_ylim(0,300 if module=='M03' else 105);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);ax.legend(frameon=False)
    ax.set_ylabel('Eligible listings' if module=='M03' else 'Fixed twelve-month eligible listings (%)')
    ax.set_title('Comparable sample by room type and price group' if module=='M03' else 'Listings retaining three eligible reviews in six months')
    fig.text(.5,.015,'Inside Airbnb Hong Kong, 27 June 2026. English screening and at least three eligible reviews per listing.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.05,1,1]);fig.savefig(folder/'01_sample_or_coverage.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    if module=='M03':
        d=summary['flow'][2:];labels=['Window','Matched listing','Room types','Valid price','English + length','Listing >=3']
        bars=ax.barh(labels[::-1],[x['n_reviews'] for x in d][::-1],color=COLORS[0]);ax.bar_label(bars,fmt='%.0f',padding=5)
        ax.set_xlim(0,33500);ax.set_xlabel('Reviews remaining');ax.set_title('Transparent preparation flow from 28,581 window reviews')
    else:
        d=language.set_index('stratum').loc[['retained_english','english_low_score','short','other_language']]
        b=ax.bar(np.arange(4),d.AI_English_n,color=[COLORS[0],COLORS[1],COLORS[1],COLORS[1]]);ax.bar_label(b,fmt='%.0f / 25',padding=4)
        ax.set_xticks(range(4),['Retained\nEnglish','English,\nlow score','Short\ntext','Other model\nlanguage']);ax.set_ylim(0,30);ax.set_ylabel('AI-coded English reviews in each 25-review stratum');ax.set_title('Language audit: stratified reference counts, not overall accuracy')
    fig.text(.5,.015,'AI-assisted computational checks. Member tasks completed as confirmed by coordinator; evaluation here uses the saved AI reference.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.05,1,1]);fig.savefig(folder/'02_flow_or_language_audit.png',dpi=170);plt.close(fig)

def run(module=None,root=ROOT):
    root=Path(root);out=root/'results';out.mkdir(exist_ok=True)
    summary,cohort,eligible,listing_measures,groups,priced=prepare(root)
    evaluation,predictions=labels_and_evaluation(root)
    language,language_summary=language_audit(root,priced)
    assert summary['eligible_reviews']==14827 and summary['eligible_listings']==1247
    assert summary['eligible_review_ids_sha256']=='a13bab92e13a409d8ba813bc8f698e6f3e1121431381ccc5ff5422b65cf37fef'
    assert np.isfinite(listing_measures[list(TOPICS)].to_numpy()).all()
    assert listing_measures[list(TOPICS)].ge(0).all().all() and listing_measures[list(TOPICS)].le(1).all().all()
    for m in ([module] if module else MODULES):
        folder=root/'modules'/m;folder.mkdir(parents=True,exist_ok=True)
        topic=MODULES[m][3]
        if topic:
            metrics=topic_summary(listing_measures,m,topic)
            assert metrics.value.between(0,100).all() and (metrics.ci_low<=metrics.value).all() and (metrics.ci_high>=metrics.value).all()
            metrics.to_csv(folder/'summary.csv',index=False)
            evaluation[evaluation.topic.eq(topic)].to_csv(folder/'AI_validation.csv',index=False)
            predictions[predictions.topic.eq(topic)].to_csv(folder/'AI_audit_predictions.csv',index=False)
            draw_topic(folder,m,metrics,evaluation)
        else:
            context_csv(summary,groups,m).to_csv(folder/'summary.csv',index=False)
            draw_context(folder,m,summary,groups,language_summary)
        dump(folder/'sample_contract.json',{'module':m,'designated_owner':MODULES[m][1],'student_id':MODULES[m][2],'n_listings':1247,'n_reviews':14827,'review_id_sha256':summary['eligible_review_ids_sha256'],'dictionary_sha256':sha(root/'labels/frozen_rules.json'),'status':'Computational module reproduced with AI assistance. Member task completion confirmed by coordinator on 1 December 2026; saved quantitative reference remains AI-coded.'})
    if module is None:
        dump(out/'summary.json',summary)
        pd.DataFrame(summary['flow']).to_csv(out/'sample_flow.csv',index=False)
        pd.DataFrame(summary['cutoffs']).to_csv(out/'price_cutoffs.csv',index=False)
        groups.to_csv(out/'sample_price_coverage.csv',index=False)
        listing_measures.to_csv(out/'listing_measures_internal.csv',index=False)
        evaluation.to_csv(out/'topic_validation_AI_reference.csv',index=False)
        predictions.to_csv(out/'topic_audit_predictions_internal.csv',index=False)
        language.to_csv(out/'language_audit_AI_reference_internal.csv',index=False)
        language_summary.to_csv(out/'language_audit_strata.csv',index=False)
        source_listings=pd.read_csv(root/'data/raw/listings.csv.gz',dtype=str,usecols=['id','price','room_type'])
        source_reviews=pd.read_csv(root/'data/raw/reviews.csv.gz',dtype=str,usecols=['id','listing_id','date'])
        reviews_window=source_reviews[source_reviews.date.between('2025-06-28','2026-06-27')]
        unmatched=reviews_window[~reviews_window.listing_id.isin(source_listings.id)]
        unmatched.to_csv(out/'unmatched_window_review_ids_internal.csv',index=False)
        checks={'raw_listing_ids_unique':bool(source_listings.id.is_unique),'review_ids_unique':bool(source_reviews.id.is_unique),'no_missing_listing_key':bool(source_listings.id.notna().all()),'unmatched_window_reviews':len(unmatched),'cohort_matches_original_contract':True,'groups_sum_to_1247':int(groups.n_listings.sum())==1247,'group_review_sum_14827':int(groups.n_reviews.sum())==14827,'all_six_month_counts_le_denominator':bool((groups.listings_with_3_reviews_6m<=groups.n_listings).all()),'topic_development_and_heldout_disjoint':True,'heldout_labels_after_freeze':True,'human_label_files_supplied':False,'peer_review_completion_reported':True}
        dump(out/'computational_checks.json',checks)
        dump(out/'run_manifest.json',{'run_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'inputs':json.loads((root/'input-manifest.json').read_text()),'versions':summary['versions'],'code_hashes':{f:sha(root/f) for f in ('analysis_core.py','run_project.py')},'dictionary_hash':sha(root/'labels/frozen_rules.json'),'label_hashes':{f.name:sha(f) for f in (root/'labels').glob('*labels.json')},'human_label_files_received':0,'peer_review_completion_reported':True,'AI_topic_labels':480,'AI_language_labels':100})
    print(f'{module or "All modules"}: {summary["eligible_listings"]} listings, {summary["eligible_reviews"]} reviews; hash {summary["eligible_review_ids_sha256"]}',flush=True)
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--module',choices=list(MODULES));args=parser.parse_args();run(args.module)

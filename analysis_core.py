import os
"""CISC7204 Class G Team 05, week-one implementation, 9 November 2026.

Each module can invoke prepare() from the same raw inputs. No module consumes
another owner's finished results. Automated dictionaries remain development
baselines until the planned human audits have been completed.
"""
from pathlib import Path
import argparse
import hashlib
import html
import importlib.metadata
import json
import platform
import re
import sys

ROOT = Path(__file__).resolve().parent
if (ROOT / 'vendor').exists():
    sys.path.insert(0, str(ROOT / 'vendor'))
import fasttext
import numpy as np
import pandas as pd

WINDOW = ('2025-06-28', '2026-06-27')
SIX_MONTH_START = '2025-12-28'
ROOMS = ['Entire home/apt', 'Private room']
GROUPS = ['Lower', 'Middle', 'Higher']
SEED = 42
BOOTSTRAPS = 1000
RULES = {
    'version': 'development-0.1', 'status': 'human label-level agreement not recomputed',
    'location': [r'\blocation\b', r'\blocated\b', r'\bneighbou?rhood\b', r'\bmtr\b', r'\bmetro\b', r'\bsubway\b', r'\btransport(?:ation)?\b', r'\bwalk(?:ing)? distance\b'],
    'cleanliness': [r'\bclean(?:liness|ed|ing)?\b', r'\bdirty\b', r'\bspotless\b', r'\bdust(?:y)?\b', r'\bhygien(?:e|ic)\b', r'\bmould\b', r'\bmold\b'],
    'space': [r'\bspacious\b', r'\bspace\b', r'\broom size\b', r'\bsmall room\b', r'\btiny\b', r'\bcramped\b', r'\bcompact\b', r'\bsize of (?:the |a )?(?:room|apartment|flat)\b'],
    'host_service': [r'\bhost\b', r'\bcommunicat(?:ion|e|ed|ing|ive)\b', r'\brespons(?:e|es|ive)\b', r'\brepl(?:y|ied|ies)\b', r'\bcheck[ -]?in\b', r'\bcheck[ -]?out\b', r'\bhelpful\b'],
}
_frozen_path = ROOT / 'labels' / 'frozen_rules.json'
if _frozen_path.exists():
    _frozen = json.loads(_frozen_path.read_text(encoding='utf-8'))
    RULES = {'version':_frozen['version'], 'status':'AI-coded audit completed; independent human label-level agreement not recomputed', **_frozen['patterns']}

MODULES = {
    'M01': ('Location', 'ZHU ZHICHENG', 'M-C6-6472-6', 'location'),
    'M02': ('Cleanliness', 'LIANG HANQUAN', 'M-C6-5324-4', 'cleanliness'),
    'M03': ('Sample and prices', 'LU YANFENG', 'M-C6-6473-5', None),
    'M04': ('Space', 'YU LEYAN', 'M-C6-6501-1', 'space'),
    'M05': ('Coverage and bias', 'GUO XIAOCHEN', 'M-C6-6514-4', None),
    'M06': ('Host service', 'WANG LINYI', 'M-C6-6635-2', 'host_service'),
}

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def normalized_text(value):
    value = html.unescape(str(value))
    value = re.sub(r'<[^>]*>', ' ', value)
    return re.sub(r'\s+', ' ', value.replace('\x00', ' ')).strip()

def alphabetic_tokens(text):
    return len(re.findall(r"[^\W\d_]+(?:['\u2019][^\W\d_]+)*", text, re.UNICODE))

def prepare(root=ROOT):
    """Load original CSVs, classify language and produce one comparable cohort."""
    root = Path(root)
    listings = pd.read_csv(root/'data/raw/listings.csv.gz', usecols=['id', 'price', 'room_type'], dtype=str)
    assert listings.id.notna().all() and listings.id.is_unique, 'Listing key must be unique'
    listings = listings.rename(columns={'id': 'listing_id'})
    listings['price_hkd'] = pd.to_numeric(listings.price.str.replace('$', '', regex=False).str.replace(',', '', regex=False), errors='coerce')
    reviews = pd.read_csv(root/'data/raw/reviews.csv.gz', usecols=['id', 'listing_id', 'date', 'comments'], dtype=str)
    assert reviews.id.notna().all(), 'Missing review identifiers'
    raw_review_count = len(reviews)
    duplicate_ids = reviews[reviews.id.duplicated(keep=False)]
    if len(duplicate_ids):
        assert all(len(g.drop_duplicates()) == 1 for _, g in duplicate_ids.groupby('id')), 'Conflicting review IDs'
    reviews = reviews.drop_duplicates('id').copy()
    reviews['date'] = pd.to_datetime(reviews.date, errors='coerce')
    in_window = reviews[reviews.date.between(*WINDOW)].copy()
    joined = in_window.merge(listings, on='listing_id', how='left', validate='many_to_one', indicator=True)
    found = joined[joined._merge.eq('both')].copy()
    room_ok = found[found.room_type.isin(ROOMS)].copy()
    priced = room_ok[np.isfinite(room_ok.price_hkd) & room_ok.price_hkd.gt(0)].copy()
    priced['text'] = priced.comments.fillna('').map(normalized_text)
    priced['alpha_tokens'] = priced.text.map(alphabetic_tokens)
    priced['language'] = 'empty'
    priced['language_score'] = 0.0
    model_path = str(root/'models/lid.176.bin')
    model = fasttext.load_model(model_path.encode('mbcs') if os.name == 'nt' else model_path)
    candidates = priced.index[priced.text.ne('')]
    for start in range(0, len(candidates), 2048):
        batch = candidates[start:start+2048]
        labels, scores = model.predict(priced.loc[batch, 'text'].tolist(), k=1)
        priced.loc[batch, 'language'] = [x[0].removeprefix('__label__') for x in labels]
        priced.loc[batch, 'language_score'] = [float(x[0]) for x in scores]
    priced['english_screen'] = priced.language.eq('en') & priced.language_score.ge(.80) & priced.alpha_tokens.ge(3)
    english = priced[priced.english_screen].copy()
    listing_counts = english.groupby('listing_id').size()
    eligible_ids = listing_counts[listing_counts.ge(3)].index
    cohort = english[english.listing_id.isin(eligible_ids)].copy()
    assert len(cohort) > 0, 'Empty eligible cohort'
    eligible_listings = cohort[['listing_id','room_type','price_hkd']].drop_duplicates('listing_id').copy()
    cutoff_rows = []
    eligible_listings['price_group'] = ''
    for room in ROOMS:
        mask = eligible_listings.room_type.eq(room)
        values = eligible_listings.loc[mask, 'price_hkd'].to_numpy()
        assert len(values) >= 3
        lo, hi = np.quantile(values, [.33, .67], method='linear')
        eligible_listings.loc[mask, 'price_group'] = np.where(values <= lo, 'Lower', np.where(values <= hi, 'Middle', 'Higher'))
        cutoff_rows.append({'room_type':room, 'p33_hkd':float(lo), 'p67_hkd':float(hi), 'n_listings':int(len(values))})
    cohort = cohort.merge(eligible_listings[['listing_id','price_group']], on='listing_id', validate='many_to_one')
    eligible_ids_sorted = sorted(cohort.id.tolist(), key=int)
    cohort_hash = hashlib.sha256(('\n'.join(eligible_ids_sorted)+'\n').encode()).hexdigest()
    for topic in ('location','cleanliness','space','host_service'):
        cohort[topic] = cohort.text.str.contains('|'.join(RULES[topic]), case=False, regex=True)
    listing_measures = cohort.groupby(['listing_id','room_type','price_group'], sort=True).agg(
        n_reviews=('id','size'), price_hkd=('price_hkd','first'),
        median_alpha_tokens=('alpha_tokens','median'),
        location=('location','mean'), cleanliness=('cleanliness','mean'),
        space=('space','mean'), host_service=('host_service','mean'),
        n_reviews_6m=('date',lambda x:int(x.ge(SIX_MONTH_START).sum())),
    ).reset_index()
    groups = listing_measures.groupby(['room_type','price_group']).agg(
        n_listings=('listing_id','size'), n_reviews=('n_reviews','sum'),
        median_price_hkd=('price_hkd','median'), min_price_hkd=('price_hkd','min'), max_price_hkd=('price_hkd','max'),
        median_reviews_per_listing=('n_reviews','median'), median_review_tokens=('median_alpha_tokens','median'),
        listings_with_3_reviews_6m=('n_reviews_6m',lambda x:int(x.ge(3).sum())),
    ).reset_index()
    groups['coverage_6m_pct'] = 100*groups.listings_with_3_reviews_6m/groups.n_listings
    flow = [
        ('Raw reviews',raw_review_count),('Unique review IDs',len(reviews)),
        ('Reviews in common twelve-month window',len(in_window)),
        ('Joined to a snapshot listing',len(found)),('Two target room types',len(room_ok)),
        ('Positive valid advertised HKD price',len(priced)),
        ('English score >= 0.80 and at least 3 alphabetic tokens',len(english)),
        ('At least 3 eligible English reviews per listing',len(cohort)),
    ]
    summary = {
        'as_of_date':'2026-11-09', 'release_date':'2026-06-27', 'review_window':list(WINDOW),
        'six_month_start':SIX_MONTH_START, 'raw_listings':len(listings), 'raw_reviews':raw_review_count,
        'duplicate_review_ids_removed':raw_review_count-len(reviews),
        'invalid_review_dates':int(reviews.date.isna().sum()),
        'window_reviews':len(in_window), 'eligible_reviews':len(cohort), 'eligible_listings':len(eligible_listings),
        'eligible_review_ids_sha256':cohort_hash, 'flow':[{'step':k,'n_reviews':int(v)} for k,v in flow],
        'cutoffs':cutoff_rows, 'groups':groups.to_dict('records'),
        'language_rule':{'model':'lid.176.bin','top_label':'en','minimum_score':.80,'minimum_alpha_tokens':3},
        'language_model_sha256':sha(root/'models/lid.176.bin'), 'dictionary_version':RULES['version'],
        'validation_status':'AI-coded development and held-out audit completed. No human language/topic labels or independent peer review have been supplied.',
        'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'fasttext-wheel':importlib.metadata.version('fasttext-wheel')},
    }
    return summary, cohort, eligible_listings, listing_measures, groups, priced

def topic_summary(listings, module, topic):
    rows=[]
    for ri, room in enumerate(ROOMS):
        for gi, group in enumerate(GROUPS):
            subset=listings[listings.room_type.eq(room)&listings.price_group.eq(group)]
            if subset.empty:
                continue
            x=subset[topic].to_numpy(dtype=float)
            rng=np.random.default_rng(SEED)
            draws=np.array([rng.choice(x,size=len(x),replace=True).mean() for _ in range(BOOTSTRAPS)])
            low,high=np.quantile(draws,[.025,.975])
            rows.append({'module_id':module,'room_type':room,'price_group':group,'metric':topic+'_mention',
                         'value':float(100*x.mean()),'unit':'percent of reviews, averaged over listings',
                         'n_listings':len(x),'n_reviews':int(subset.n_reviews.sum()),'window':'2025-06-28/2026-06-27',
                         'ci_low':float(100*low),'ci_high':float(100*high),'bootstrap_n':BOOTSTRAPS,
                         'seed':SEED,'validation':'AI-coded audit only; independent human label-level agreement not recomputed'})
    return pd.DataFrame(rows)

def create_audits(cohort, priced, module_folder):
    """The held-out sheets deliberately exclude model predictions."""
    audit_root=module_folder/'human_audits'
    audit_root.mkdir(exist_ok=True)
    sampled=cohort.sample(n=min(120,len(cohort)),random_state=SEED).copy()
    development=sampled.iloc[:60][['id','listing_id','room_type','price_group','text']].copy()
    heldout=sampled.iloc[60:120][['id','listing_id','room_type','price_group','text']].copy()
    for frame in (development,heldout):
        for topic in ('location','cleanliness','space','host_service'):
            frame['human_'+topic]=''
        frame['coder']=''
        frame['coding_note']=''
    development.to_csv(audit_root/'topic_development_60.csv',index=False)
    heldout.to_csv(audit_root/'topic_heldout_60_blind.csv',index=False)
    assert set(development.id).isdisjoint(heldout.id)
    language_pool=priced.copy()
    language_pool['audit_stratum']=np.select([
        language_pool.alpha_tokens.lt(3),
        language_pool.language.eq('en')&language_pool.language_score.lt(.8),
        language_pool.english_screen,
    ],['short','english_low_score','retained_english'],default='other_language')
    frames=[]
    for i,(stratum,n) in enumerate([('short',25),('english_low_score',25),('retained_english',25),('other_language',25)]):
        pool=language_pool[language_pool.audit_stratum.eq(stratum)]
        frames.append(pool.sample(n=min(n,len(pool)),random_state=SEED+i))
    audit=pd.concat(frames)
    if len(audit)<100:
        remainder=language_pool[~language_pool.id.isin(audit.id)]
        audit=pd.concat([audit,remainder.sample(n=min(100-len(audit),len(remainder)),random_state=SEED+4)])
    audit=audit.sample(frac=1,random_state=SEED+5).reset_index(drop=True)
    audit[['id','audit_stratum','language','language_score','alpha_tokens','english_screen']].to_csv(
        audit_root/'language_sampling_key_do_not_open_before_labels.csv',index=False)
    audit=audit[['id','listing_id','text']].copy()
    audit['human_language']=''; audit['mixed_or_uncertain']=''; audit['reviewer']=''; audit['note']=''
    audit.to_csv(audit_root/'language_audit_100_blind.csv',index=False)
    assert len(audit)==100 and audit.id.is_unique

def save_outputs(root=ROOT, only_module=None):
    root=Path(root)
    out=root/'analysis_outputs'; out.mkdir(exist_ok=True)
    summary,cohort,eligible,listings,groups,priced=prepare(root)
    (out/'analysis_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    (out/'dictionary_development_0_1.json').write_text(json.dumps(RULES,indent=2),encoding='utf-8')
    pd.DataFrame(summary['flow']).to_csv(out/'sample_flow.csv',index=False)
    pd.DataFrame(summary['cutoffs']).to_csv(out/'price_cutoffs.csv',index=False)
    groups.to_csv(out/'sample_price_coverage.csv',index=False)
    cohort[['id','listing_id','room_type','price_group']].to_csv(out/'eligible_review_ids.csv',index=False)
    target_modules=[only_module] if only_module else list(MODULES)
    for module in target_modules:
        title,owner,student_id,topic=MODULES[module]
        folder=root/'modules'/module; folder.mkdir(parents=True,exist_ok=True)
        if topic:
            metrics=topic_summary(listings,module,topic)
            metrics.to_csv(folder/(module+'_development_metrics.csv'),index=False)
        else:
            metrics=groups.copy()
            metrics.insert(0,'module_id',module)
            metrics.to_csv(folder/(module+'_context_summary.csv'),index=False)
        (folder/'sample_contract.json').write_text(json.dumps({
            'module_id':module,'owner':owner,'student_id':student_id,
            'eligible_review_ids_sha256':summary['eligible_review_ids_sha256'],
            'eligible_listings':len(eligible),'eligible_reviews':len(cohort),
            'cutoffs':summary['cutoffs'],'status':'AI-assisted initial implementation. Owner run, human audits and paired review remain scheduled.'
        },indent=2),encoding='utf-8')
    if only_module is None:
        create_audits(cohort,priced,out)
        (out/'run_manifest.json').write_text(json.dumps({
            'inputs':json.loads((root/'input-manifest.json').read_text(encoding='utf-8')),
            'analysis_code_sha256':sha(root/'analysis_core.py'),'versions':summary['versions'],
            'cohort_sha256':summary['eligible_review_ids_sha256'],
            'human_language_labels_completed':0,'human_topic_labels_completed':0,
            'peer_review_completed':False,
        },indent=2),encoding='utf-8')
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--module',choices=list(MODULES))
    args=parser.parse_args()
    report=save_outputs(only_module=args.module)
    print(json.dumps(report,indent=2,ensure_ascii=False),flush=True)


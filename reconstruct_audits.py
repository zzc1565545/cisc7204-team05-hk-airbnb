"""Reconstruct deterministic text audit inputs from the licensed cached data.

This script never creates human labels and never overwrites a different audit
file. Public research ZIPs omit raw review text and can rebuild these inputs.
"""
from pathlib import Path
import hashlib,shutil,sys
ROOT=Path(__file__).resolve().parent
if (ROOT/'vendor').exists():sys.path.insert(0,str(ROOT/'vendor'))
from analysis_core import prepare,create_audits
summary,cohort,eligible,listing_measures,groups,priced=prepare(ROOT)
scratch=ROOT/'build/reconstructed_audit_inputs';scratch.mkdir(parents=True,exist_ok=True)
create_audits(cohort,priced,scratch)
target=ROOT/'audit_inputs';target.mkdir(exist_ok=True)
for source in (scratch/'human_audits').glob('*.csv'):
    destination=target/source.name
    if destination.exists():
        if hashlib.sha256(destination.read_bytes()).digest()!=hashlib.sha256(source.read_bytes()).digest():
            raise RuntimeError('Existing audit input differs; preserve it and inspect: '+str(destination))
    else:shutil.copy2(source,destination)
print('Four deterministic audit inputs verified or reconstructed; no human labels generated.')

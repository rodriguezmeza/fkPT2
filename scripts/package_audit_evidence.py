#!/usr/bin/env python3
"""Package selected fkPT2 review evidence, stripping host-specific path prefixes."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]
DATE='2026-12-01'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=ROOT/'work/fkpt2-audit')
    p.add_argument('--output',type=Path,default=ROOT/'output/pdf'/f'fkpt2_review_evidence_{DATE}.zip')
    a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
    paths=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=ROOT).decode().split('\0')
    source={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sorted(set(paths)) if name and (ROOT/name).is_file() and not name.startswith('output/')}
    def clean(s):
        s=s.replace(str(ROOT),'<CHECKOUT>').replace(str(ROOT.parent),'<SOURCE_PARENT>').replace(str(Path.home()),'<HOME>')
        return re.sub(r'/(?:private/)?var/folders/[^\s"\']+', '<TEMP_PATH>', s)
    names=('baseline.json','serial-metrics.json','openmp-metrics.json','recorded-analysis.json',
           'toolchain.json','public-services.json','verification.json','pdf-validation.json',
           'class-toolchain-finding.json','publication-scan.json')
    files=[a.work/name for name in names if (a.work/name).is_file()]
    files+=list((a.work/'logs').glob('*.log'))
    files+=list((ROOT/'docs/reports').glob('*.md'))
    files+=list((ROOT/'scripts').glob('*audit*.py'))+[ROOT/'scripts/audit_numerics.py',ROOT/'scripts/run_analysis_checks.py']
    manifest={'review_date':DATE,'base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'scope':'Development checkout including pre-existing uncommitted work. Historical logs are labelled by stage; earlier tutor spellings are retained only in original logs.',
              'source_sha256':source,'commands':'See verification.json and stage logs. Timings were collected separately from heavy build/test jobs.'}
    with zipfile.ZipFile(a.output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        archive.writestr('manifest.json',json.dumps(manifest,indent=2)+'\n')
        for path in sorted(set(files)):
            name=str(path.relative_to(a.work)) if path.is_relative_to(a.work) else str(path.relative_to(ROOT))
            archive.writestr(name,clean(path.read_text(errors='replace')))
    print(a.output)

if __name__=='__main__':main()

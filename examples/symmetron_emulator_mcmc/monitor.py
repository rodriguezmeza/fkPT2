#!/usr/bin/env python3
"""Track this production execution and aggregate model-specific verified reports."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import numpy as np

from production import ROOT, SURVEYS
from fkpt2_inference import atomic_json
from report import compare, analysis_work


def snapshot(work, surveys):
    entries = {}
    repair_root=work/'emulator_repair'
    processes=repair_root/'processes.json'
    generation=json.loads(processes.read_text()).get('generation',{}) if processes.exists() else {}
    repair_path=Path(generation.get('output',repair_root/'smooth'))/'generation.json'
    repair=json.loads(repair_path.read_text()).get('studies',{}) if repair_path.exists() else {}
    progress_path=repair_root/'progress.json'
    repair_progress=json.loads(progress_path.read_text()) if progress_path.exists() else {}
    controllers=json.loads((work/'controllers.json').read_text()) if (work/'controllers.json').exists() else {}
    priority_path=work/'emulator_repair/cpu-priority.json'
    priority=json.loads(priority_path.read_text()) if priority_path.exists() else {}
    for survey in surveys:
        for model in ('fast', 'full'):
            path = work/f'state/{survey}_{model}.json'
            entry = json.loads(path.read_text()) if path.exists() else dict(stage='queued')
            if model=='fast' and repair_progress.get('analysis_work')==str(analysis_work(work,model)):
                current=repair_progress.get('studies',{}).get(survey,{})
                entry.update({k:v for k,v in current.items() if k in ('stage','detail')})
            if model=='full' and priority.get('full_workers_paused_utc') and not priority.get('full_workers_resumed_utc'):
                entry['resource_state']='Paused temporarily to prioritize fast-model target generation; automatic resume enabled'
            if model=='fast' and survey in repair:
                entry['repair_targets_completed']=repair[survey]['completed']
                entry['repair_targets_planned']=repair[survey]['planned']
            output = analysis_work(work, model)/survey/model
            dataset = output/('basis-targets.npz' if model=='fast' and (output/'basis-targets.npz').exists() else 'dataset.npz')
            if dataset.exists():
                with np.load(dataset, allow_pickle=False) as bundle:
                    values=bundle['Y'] if 'Y' in bundle else bundle['y']
                    entry.update(targets_completed=len(values), targets_planned=len(bundle['X']))
            else:
                config = json.loads((work/f'configs/{survey}_{model}.json').read_text())
                entry.update(targets_completed=0, targets_planned=config['training']['samples'])
            # Native basis chunks can be committed before the next combined
            # NPZ materialization, especially after a partial-chunk resume.
            ledger=output/'generation.json'
            if model=='fast' and ledger.exists():
                native_generation=json.loads(ledger.read_text())
                if 'chunks' in native_generation:
                    entry.update(targets_completed=native_generation['completed'],
                                 targets_planned=native_generation.get('planned',entry['targets_planned']))
            gate = output/'validation.json'
            if gate.exists():
                validation = json.loads(gate.read_text())
                entry['emulator_validation_passed'] = validation.get('passed')
                if model=='fast' and output!=work/survey/model:
                    fresh=output/'validation-fresh.json'
                    second_report=json.loads(fresh.read_text()) if fresh.exists() else {}
                    second=second_report.get('passed')
                    running='max_emulator_chi2' not in validation or 'max_emulator_chi2' not in second_report
                    entry['emulator_validation_passed']=None if running else bool(validation.get('passed') and second)
                    if running:entry['stage']='validating'
                    if controllers.get('fast',{}).get('phase')=='prefix-recovery' and not running:
                        entry['stage']='validated' if entry['emulator_validation_passed'] else 'generating'
            backend = 'delayed' if (output/'run-delayed.json').exists() else 'emulator'
            progress = output/f'chains/{backend}.progress'
            if progress.exists():
                lines = [s for s in progress.read_text().splitlines() if s.strip()]
                data_lines = [line for line in lines if not line.lstrip().startswith('#')]
                if data_lines:
                    entry['cobaya_progress_header'] = lines[0]
                    entry['cobaya_progress_latest'] = data_lines[-1]
            screens = sorted(output.glob('delayed-screening.*.json'))
            if screens:
                entry['native_corrected_screening'] = [json.loads(p.read_text())['totals'] for p in screens]
            entries[f'{survey}/{model}'] = entry
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--survey', nargs='+', choices=SURVEYS, default=list(SURVEYS))
    parser.add_argument('--interval', type=float, default=60)
    args = parser.parse_args()
    work = args.work.resolve()
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('MPLCONFIGDIR', str(work/'matplotlib-cache'))
    previous = None
    own_summary_time = None
    while True:
        entries = snapshot(work, args.survey)
        clock = datetime.now(ZoneInfo('America/Mexico_City')).isoformat()
        current = {name:(entry['stage'], entry.get('cobaya_progress_latest')) for name,entry in entries.items()}
        summary = work/'comparison/summary.json'
        summary_time = summary.stat().st_mtime_ns if summary.exists() else None
        if current != previous or summary_time != own_summary_time:
            with (work/'.comparison.lock').open('w') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    compare(work, args.survey, make_plots=True)
                except Exception as error:
                    atomic_json(work/'comparison/report-error.json', dict(error=str(error), time=clock))
            own_summary_time = summary.stat().st_mtime_ns if summary.exists() else None
            previous = current
        completed = sum(e['stage'] == 'complete' for e in entries.values())
        failed = sum(e['stage'] == 'failed' for e in entries.values())
        emulator_failed = sum(e.get('emulator_validation_passed') is False for e in entries.values())
        fast_passed=sum(e.get('emulator_validation_passed') is True for name,e in entries.items() if name.endswith('/fast'))
        report = dict(updated=clock, timezone='America/Mexico_City',
                      completed_studies=completed, total_studies=len(entries), failed_studies=failed,
                      failed_emulator_validation=emulator_failed,
                      fast_emulators_passed=fast_passed,
                      studies=entries, scope='Production progress; posterior constraints require completed native/convergence checks')
        atomic_json(work/'live-status.json', report)
        lines = [f'Symmetron production — {clock}',
                 f'Completed: {completed}/{len(entries)}; execution failures: {failed}; failed current emulator gates: {emulator_failed}',
                 f'Fast repair: {fast_passed}/{len(args.survey)} emulators passed both accuracy checks',
                 'Fast models require passed original and fresh emulator gates before emulator-only sampling.', '']
        for name, entry in entries.items():
            lines.append(f"{name:20s} {entry['stage']:20s} targets={entry['targets_completed']}/{entry['targets_planned']}")
            if 'repair_targets_completed' in entry:
                lines.append(f"  Repaired targets: {entry['repair_targets_completed']}/{entry['repair_targets_planned']}")
            if entry.get('resource_state'):lines.append('  '+entry['resource_state'])
            if entry.get('error'):
                lines.append('  '+entry['error'])
            if entry.get('cobaya_progress_latest'):
                lines.extend(['  '+entry['cobaya_progress_header'], '  '+entry['cobaya_progress_latest']])
        (work/'live-status.txt').write_text('\n'.join(lines)+'\n')
        if all((work/f'execution-{model}.json').exists() for model in ('fast', 'full')):
            with (work/'.comparison.lock').open('w') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                final = compare(work, args.survey, make_plots=True)
            atomic_json(work/'monitor-finished.json', dict(time=clock, complete=final['complete']))
            break
        time.sleep(args.interval)


if __name__ == '__main__':
    main()

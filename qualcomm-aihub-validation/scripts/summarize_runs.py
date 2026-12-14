"""Summarize saved validation evidence without submitting cloud jobs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np


def summarize(root):
    result=[]
    for report_path in sorted(root.glob('*/validation.json')):
        report=json.loads(report_path.read_text(encoding='utf-8'))
        directory=report_path.parent
        profile_path=directory/'profile.json'
        profile=json.loads(profile_path.read_text(encoding='utf-8')) if profile_path.exists() else {}
        summary=profile.get('execution_summary',{})
        placements=Counter(row.get('compute_unit','unknown') for row in profile.get('execution_detail',[]))
        times=summary.get('all_inference_times',[])
        result.append({'run':directory.name,'passed':report.get('passed'),
            'snapshot_passed':report['snapshot_passed'],'stream_passed':report['stream_passed'],
            'completed_stream_steps':len(report['stream_checks']),
            'output_errors':{n:{k:c.get(k) for k in ['passed','max_abs','nrmse']} for n,c in report['snapshot_checks'].items()},
            'estimated_inference_time_us':summary.get('estimated_inference_time'),
            'recorded_inference_count':len(times),
            'recorded_median_us':float(np.median(times)) if times else None,
            'recorded_p95_us':float(np.percentile(times,95)) if times else None,
            'estimated_inference_peak_memory_bytes':summary.get('estimated_inference_peak_memory'),
            'compute_unit_detail_counts':dict(placements),'jobs':report['jobs']})
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('outputs',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    text=json.dumps(summarize(args.outputs),ensure_ascii=False,indent=2)
    if args.out:args.out.write_text(text,encoding='utf-8')
    else:print(text)


if __name__=='__main__':
    main()

"""Validate actual exported predictions; keep smoke and full reproduction separate."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--package', required=True, type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    result = json.loads(args.report.read_text(encoding='utf-8'))
    reference = json.loads((args.package/'provenance/verification.json').read_text(encoding='utf-8'))['full_inference']
    required = ['checkpoint_sha256', 'source_weights', 'inference_model_count',
                'test_archive_identity', 'smooth', 'sinkhorn_iters', 'sinkhorn_strength',
                'alpha', 'lora_alpha_mode', 'view_fusion', 'view_conf_pow', 'zoom_view', 'zoom_weight']
    for key in required:
        if key not in result or result[key] != reference[key]:
            raise ValueError(f'Reproduction configuration mismatch: {key}')
    if result.get('smoke_only') is not args.smoke:
        raise ValueError('Smoke/full mode mismatch')
    prediction = args.report.parent/'pred_results.csv'
    with prediction.open('rb') as stream:
        actual_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual_hash != result.get('csv_sha256'):
        raise ValueError('Actual prediction CSV differs from reported SHA256')
    with prediction.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.reader(stream))
    expected_rows = 32 if args.smoke else 49857
    if len(rows) != expected_rows or result.get('rows') != expected_rows:
        raise ValueError(f'Expected {expected_rows} rows')
    if len({r[0] for r in rows}) != len(rows):
        raise ValueError('Duplicate prediction filenames')
    if not all(len(r) == 2 and len(r[1]) == 4 and r[1].isascii() and r[1].isdigit()
               and 0 <= int(r[1]) < 500 for r in rows):
        raise ValueError('Invalid prediction CSV format')
    if not args.smoke:
        if result.get('differences_vs_recorded_submission') != 0:
            raise ValueError('Predictions differ from recorded submission, or comparison is missing')
        if actual_hash != reference['csv_sha256']:
            raise ValueError('Full prediction CSV differs from recorded submission')
    print('SMOKE_PASS: 32 images; this is not full-score reproduction' if args.smoke
          else 'PASS: 49,857 rows exactly match the recorded submission', flush=True)


if __name__ == '__main__':
    main()

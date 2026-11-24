"""Validate a CSV against sample_submission with standard library only."""
import argparse, csv, hashlib, math
from pathlib import Path

def check(sample, submission, expected_rows=None):
    with Path(sample).open(encoding='utf-8-sig', newline='') as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != ['id', 'is_fraud']:
            raise ValueError('Sample columns must be id,is_fraud')
        expected = [r['id'] for r in reader]
    if not expected or len(set(expected)) != len(expected) or any(not x for x in expected):
        raise ValueError('Sample IDs must be nonempty and unique')
    with Path(submission).open(encoding='utf-8-sig', newline='') as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != ['id', 'is_fraud']:
            raise ValueError('Submission columns must be id,is_fraud')
        actual = []
        for i, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f'Malformed CSV at line {i}')
            actual.append(row['id'])
            p = float(row['is_fraud'])
            if not math.isfinite(p) or not 0 <= p <= 1:
                raise ValueError(f'Invalid probability at line {i}')
    if expected_rows is not None and len(actual) != expected_rows:
        raise ValueError(f'Expected {expected_rows} rows, got {len(actual)}')
    if actual != expected:
        raise ValueError('IDs/order/row count do not match sample_submission')
    return {'rows': len(actual), 'sha256': hashlib.sha256(Path(submission).read_bytes()).hexdigest()}

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--sample', required=True)
    p.add_argument('--submission', required=True)
    p.add_argument('--expected-rows', type=int)
    a = p.parse_args()
    print(check(a.sample, a.submission, a.expected_rows))

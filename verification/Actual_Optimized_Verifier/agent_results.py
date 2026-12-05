"""Combine independently written verifier journals; preserve every proved pass."""
import hashlib
import json
from pathlib import Path


def load_verified_results(base):
    base = Path(base)
    root = base.parent / 'verification_database'
    if not (root / 'SHA256.json').is_file():
        root = Path(__file__).resolve().parent.parent
    manifest = json.loads((root / 'SHA256.json').read_text())
    paths = {int(Path(p).stem.split('_')[1]): p for p in manifest if '/all_orders_json/' in p}
    from batch_spectral import runtime_fingerprints
    fingerprints = runtime_fingerprints(root)
    signature = hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest()
    journals = [base / 'spectral_batch/results.jsonl']
    journals += sorted((base / 'spectral_agents').glob('*/results.jsonl'))
    result = {}
    for journal in journals:
        if not journal.exists():
            continue
        configuration = json.loads((journal.parent / 'configuration.json').read_text())
        assert configuration['signature'] == signature, str(journal)
        with journal.open() as stream:
            for line in stream:
                if not line.endswith('\n'):
                    continue
                item = json.loads(line)
                n = item['n']
                assert n in paths and item['signature'] == signature, (journal, n)
                if item['status'] == 'pass':
                    assert item['path'] == paths[n]
                    assert item['sha256'] == manifest[paths[n]]
                    D, L, U = (int(item['bound'][k]) for k in ('Delta', 'ell', 'u'))
                    assert D > 0 and 0 < L <= U <= 4 * L, (journal, n)
                if result.get(n, {}).get('status') == 'pass':
                    continue
                if journal.parent.name != 'spectral_batch':
                    item = dict(item, agent_source=str(journal.relative_to(base)))
                result[n] = item
    return result

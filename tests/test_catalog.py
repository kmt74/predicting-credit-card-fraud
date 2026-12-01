"""Meaningful failures for version/score attribution and documentation links."""
import copy,json,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from validate_catalog import validate_registry,validate_markdown


class Tests(unittest.TestCase):
    def catalog(self):return json.loads((ROOT/'reports/experiments/registry.json').read_text(encoding='utf-8'))
    def test_repository_catalog_is_evidence_backed(self):
        c=validate_registry(ROOT);self.assertGreaterEqual(c['versions'],14);self.assertGreaterEqual(c['metrics'],18)
    def test_edited_score_without_evidence_is_rejected(self):
        d=self.catalog();d['versions'][0]['metrics'][0]['value']+=.001
        with self.assertRaisesRegex(AssertionError,'disagrees'):validate_registry(ROOT,d)
    def test_csv_score_without_matching_row_is_rejected(self):
        d=self.catalog();v=next(v for v in d['versions'] if v['id']=='t03')
        v['metrics'][0]['source']['row_key']['candidate']='nonexistent-candidate'
        with self.assertRaisesRegex(AssertionError,'exactly one row'):validate_registry(ROOT,d)
    def test_edited_csv_score_is_rejected(self):
        d=self.catalog();v=next(v for v in d['versions'] if v['id']=='t03')
        v['metrics'][0]['value']+=.001
        with self.assertRaisesRegex(AssertionError,'disagrees'):validate_registry(ROOT,d)
    def test_reproduction_cannot_be_labeled_as_new_training(self):
        d=self.catalog();v=copy.deepcopy(d['versions'][0]);v.update(id='invalid-external',category='public_reproduction',uses_public_predictions=True,trains_new_base_models=True);d['versions'].append(v)
        with self.assertRaisesRegex(AssertionError,'Reproduction'):validate_registry(ROOT,d)
    def test_current_pending_release_cannot_inherit_public_score(self):
        d=self.catalog();v=next(v for v in d['versions'] if v['id']==d['active_version'])
        v['metrics']=[copy.deepcopy(next(m for x in d['versions'] for m in x['metrics'] if m['scope']=='public'))]
        with self.assertRaisesRegex(AssertionError,'Pending full'):validate_registry(ROOT,d)
    def test_missing_notebook_coverage_is_rejected(self):
        d=self.catalog();d['versions']=[v for v in d['versions'] if v['id']!='v2']
        with self.assertRaisesRegex(AssertionError,'coverage'):validate_registry(ROOT,d)
    def test_duplicate_ids_are_rejected(self):
        d=self.catalog();d['versions'].append(copy.deepcopy(d['versions'][0]))
        with self.assertRaisesRegex(AssertionError,'Duplicate'):validate_registry(ROOT,d)
    def test_broken_and_escaped_links(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);p=root/'README.md';p.write_text('[local](My%20Report.md) [web](https://example.org/x) [anchor](#x)',encoding='utf-8')
            with self.assertRaisesRegex(AssertionError,'Broken'):validate_markdown(root)
            (root/'My Report.md').write_text('# Report',encoding='utf-8')
            self.assertEqual(validate_markdown(root)['local_links'],1)
    def test_active_catalog_has_no_external_prediction_entrypoint(self):
        self.assertFalse(any(v['uses_public_predictions'] for v in self.catalog()['versions']))
        self.assertFalse((ROOT/'notebooks/v7_rank_reproduction_and_refinements.ipynb').exists())
        self.assertFalse((ROOT/'src/s6e11_rank_v7/inputs.py').exists())


if __name__=='__main__':unittest.main(verbosity=2)

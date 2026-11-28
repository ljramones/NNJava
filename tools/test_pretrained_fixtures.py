"""Small committed reference integrity checks; no Python numerical packages or model downloads."""
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'nnjava-integration-tests/src/test/resources/pretrained/gguf'


class PretrainedFixtureIntegrityTest(unittest.TestCase):
    def test_seeded_fixture_provenance_and_hashes(self):
        exporter = hashlib.sha256((ROOT / 'tools/pretrained/generate_gguf_fixture.py').read_bytes()).hexdigest()
        for profile in ('q4', 'mixed', 'float'):
            with self.subTest(profile=profile):
                folder = FIXTURES / profile
                reference = json.loads((folder / 'reference.json').read_text())
                self.assertNotIn('source', reference, 'Original seeded fixtures must not claim an external source manifest')
                self.assertEqual(exporter, reference['exporter_sha256'])
                self.assertEqual(hashlib.sha256((folder / 'model.gguf').read_bytes()).hexdigest(), reference['gguf_sha256'])

    def test_generation_ids_agree_with_complete_reference_rows(self):
        for profile in ('q4', 'mixed', 'float'):
            with self.subTest(profile=profile):
                reference = json.loads((FIXTURES / profile / 'reference.json').read_text())
                self.assertEqual(len(reference['input_ids']), len(reference['logits']))
                rows = reference['generation_logits']
                self.assertEqual(len(reference['generated_ids']), len(rows))
                self.assertEqual(reference['generated_ids'], [row.index(max(row)) for row in rows])
                self.assertTrue(all(len(row) == 48 for row in [*rows, *reference['logits']]))


if __name__ == '__main__':
    unittest.main()

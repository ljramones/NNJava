"""Release contract tests: version isolation, dependency boundaries, integrity and candidate gating."""
import json
from pathlib import Path
import shutil
import tempfile
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET
import zipfile

from release_support import (NS, check_version, coordinates, extract_zip, install_commands, load_manifest,
                             rewrite_versions, verify_bundle, write_checksums, write_zip)

ROOT = Path(__file__).resolve().parents[1]


class ReleaseContractTest(unittest.TestCase):
    def source_contract(self, target):
        manifest = load_manifest(ROOT)
        files = [ROOT / 'pom.xml', ROOT / 'release/manifest.json']
        for path in ROOT.glob('*/pom.xml'): files.append(path)
        files += list(ROOT.glob('examples/*/pom.xml'))
        files += list(ROOT.glob('*/src/main/java/module-info.java'))
        for path in set(files):
            out = target / path.relative_to(ROOT); out.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, out)
        return manifest

    def bundle(self, root):
        version = '0.1.0-rc1'
        pom = root / f'maven/org/dynamisengine/nnjava-parent/{version}/nnjava-parent-{version}.pom'
        pom.parent.mkdir(parents=True)
        pom.write_text(f'<project xmlns="{NS[1:-1]}"><groupId>org.dynamisengine</groupId><artifactId>nnjava-parent</artifactId><version>{version}</version><packaging>pom</packaging></project>')
        artifact = {'artifact': 'nnjava-parent', 'packaging': 'pom', 'jpms': None, 'files': [pom.relative_to(root).as_posix()]}
        manifest = {'group': 'org.dynamisengine', 'java_release': 25, 'artifacts': [artifact], 'open_gates': [{'required_for_final': True, 'status': 'open'}]}
        (root / 'build-info.json').write_text(json.dumps({'schema': 1, 'version': version, 'artifacts': [artifact]}))
        (root / 'compatibility.json').write_text(json.dumps(manifest))
        for name in ['LICENSE', 'README.md', 'install.py', 'release_support.py']: (root / name).write_text('fixture')
        write_zip(root / 'source.zip', [('pom.xml', pom)])
        write_checksums(root)
        return pom

    def test_inventory_and_public_bom_match_the_real_modules(self):
        manifest = load_manifest(ROOT)
        self.assertEqual(len(manifest['artifacts']), 18)
        # The CPU and GPU kernels are DynamisMLKernels artifacts, released from that repository.
        self.assertFalse({'nnjava-cpu-kernels', 'nnjava-gpu-primitives'} & {item['artifact'] for item in manifest['artifacts']})
        self.assertEqual(sum(item['packaging'] == 'jar' for item in manifest['artifacts']), 16)
        self.assertIn('nnjava-examples', {item['artifact'] for item in manifest['artifacts']})
        self.assertNotIn('nnjava-benchmarks', {item['artifact'] for item in manifest['artifacts']})

    def test_final_version_requires_every_required_gate_closed(self):
        manifest = load_manifest(ROOT)
        # Q4-FP16-LONG is closed by tier (docs/q4-fp16-long-tiers-2026-12-08.md); no required gate remains open.
        self.assertEqual({gate['id']: gate['status'] for gate in manifest['open_gates']}, {'Q4-FP16-LONG': 'closed'})
        check_version('0.1.0', manifest)
        check_version('0.1.0-rc1', manifest)
        for value in ['0.1.0-SNAPSHOT', '../0.1.0-rc1', '0.1.0; echo bad']:
            with self.assertRaises(ValueError): check_version(value, manifest)
        reopened = dict(manifest, open_gates=[dict(manifest['open_gates'][0], status='open')])
        with self.assertRaises(ValueError): check_version('0.1.0', reopened)
        check_version('0.1.0-rc2', reopened)
        check_version('0.1.0', dict(manifest, open_gates=[dict(manifest['open_gates'][0], required_for_final=False, status='open')]))

    def test_isolated_version_rewrite_preserves_upstream_and_example_coordinates(self):
        original = (ROOT / 'pom.xml').read_bytes()
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp); manifest = self.source_contract(target)
            other = target / 'external/pom.xml'; other.parent.mkdir()
            other.write_text(f'<project xmlns="{NS[1:-1]}"><groupId>other</groupId><artifactId>nnjava-core</artifactId><version>0.1.0-SNAPSHOT</version></project>')
            changed = rewrite_versions(target, '0.1.0-rc1', manifest, 'deadbeef')
            self.assertIn('nnjava-bom/pom.xml', changed)
            for item in manifest['artifacts']:
                self.assertEqual(coordinates(target / item['directory'] / 'pom.xml')[2], '0.1.0-rc1')
            self.assertEqual(coordinates(other)[2], '0.1.0-SNAPSHOT')
            self.assertEqual(coordinates(target / 'examples/consumer/pom.xml')[2], '1.0-SNAPSHOT')
            root = ET.parse(target / 'pom.xml').getroot()
            self.assertEqual(root.findtext(NS + 'parent/' + NS + 'version'), '1.0.1')
            self.assertEqual(root.findtext(NS + 'properties/' + NS + 'vectrix.version'), ET.fromstring(original).findtext(NS + 'properties/' + NS + 'vectrix.version'))
            self.assertEqual(root.findtext(NS + 'properties/' + NS + 'dynamisgpu.version'), ET.fromstring(original).findtext(NS + 'properties/' + NS + 'dynamisgpu.version'))
            self.assertEqual(root.findtext(NS + 'scm/' + NS + 'tag'), 'deadbeef')
        self.assertEqual((ROOT / 'pom.xml').read_bytes(), original)

    def test_numerical_dependency_pins_match_the_poms(self):
        manifest = load_manifest(ROOT)
        root = ET.parse(ROOT / 'pom.xml').getroot()
        self.assertEqual(manifest['dependencies']['dynamismlkernels'], root.findtext(NS + 'properties/' + NS + 'dynamismlkernels.version'))
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp); self.source_contract(target)
            path = target / 'nnjava-bom/pom.xml'; tree = ET.parse(path)
            tree.getroot().find(NS + 'properties/' + NS + 'dynamismlkernels.version').text = '0.0.9'
            tree.write(path)
            with self.assertRaisesRegex(ValueError, 'dynamismlkernels'): load_manifest(target)

    def test_transitive_runtime_leakage_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp); self.source_contract(target)
            path = target / 'nnjava-inference/pom.xml'; tree = ET.parse(path)
            dep = ET.SubElement(tree.getroot().find(NS + 'dependencies'), NS + 'dependency')
            ET.SubElement(dep, NS + 'groupId').text = 'org.dynamisengine'
            ET.SubElement(dep, NS + 'artifactId').text = 'nnjava'
            tree.write(path)
            with self.assertRaisesRegex(ValueError, 'isolation'): load_manifest(target)

    def test_jpms_registry_mismatches_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp); self.source_contract(target)
            path = target / 'nnjava-inference/src/main/java/module-info.java'
            path.write_text('module wrong.module {}')
            with self.assertRaisesRegex(ValueError, 'JPMS'): load_manifest(target)

    def test_public_bom_cannot_advertise_undistributed_development_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp); self.source_contract(target)
            path = target / 'nnjava-bom/pom.xml'; tree = ET.parse(path)
            dependencies = tree.getroot().find(NS + 'dependencyManagement/' + NS + 'dependencies')
            dep = ET.SubElement(dependencies, NS + 'dependency')
            ET.SubElement(dep, NS + 'groupId').text = 'org.dynamisengine'
            ET.SubElement(dep, NS + 'artifactId').text = 'nnjava-integration-tests'
            ET.SubElement(dep, NS + 'version').text = '${nnjava.version}'
            tree.write(path)
            with self.assertRaisesRegex(ValueError, 'BOM'): load_manifest(target)

    def test_bundle_integrity_checks_include_metadata_and_unindexed_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); pom = self.bundle(root)
            self.assertEqual(verify_bundle(root)['version'], '0.1.0-rc1')
            pom.write_text(pom.read_text() + '\n')
            with self.assertRaisesRegex(ValueError, 'integrity'): verify_bundle(root)
            write_checksums(root)
            extra = root / 'unindexed.txt'; extra.write_text('extra')
            with self.assertRaisesRegex(ValueError, 'Unindexed'): verify_bundle(root)

    def test_checksum_paths_and_zip_entries_cannot_escape_the_bundle(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); self.bundle(root)
            with (root / 'SHA256SUMS').open('a') as stream: stream.write('0' * 64 + '  ../outside\n')
            with self.assertRaisesRegex(ValueError, 'path'): verify_bundle(root)
            malicious = root / 'bad.zip'
            with zipfile.ZipFile(malicious, 'w') as z: z.writestr('../outside', b'bad')
            with self.assertRaisesRegex(ValueError, 'path'): extract_zip(malicious, root / 'out')
            self.assertFalse((root / 'outside').exists())

    def test_same_payload_zip_is_stable_and_install_commands_preserve_spaces(self):
        with tempfile.TemporaryDirectory(prefix='nnjava release ') as temp:
            root = Path(temp); payload = root / 'input'; payload.write_text('same bytes')
            write_zip(root / 'a.zip', [('nested/file', payload)])
            write_zip(root / 'b.zip', [('nested/file', payload)])
            self.assertEqual((root / 'a.zip').read_bytes(), (root / 'b.zip').read_bytes())
            self.bundle(root)
            info = verify_bundle(root)
            commands = install_commands(root, info, root / 'repository with spaces')
            self.assertEqual(len(commands), 1)
            self.assertIn('-Dmaven.repo.local=' + str((root / 'repository with spaces').resolve()), commands[0])
            self.assertTrue(any(value.startswith('-Dfile=') and 'nnjava release ' in value for value in commands[0]))
            self.assertNotIn('deploy', ' '.join(commands[0]))

    def test_documented_installer_does_not_mutate_its_own_checksummed_bundle(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); self.bundle(root)
            shutil.copyfile(ROOT / 'tools/release_install.py', root / 'install.py')
            shutil.copyfile(ROOT / 'tools/release_support.py', root / 'release_support.py')
            write_checksums(root)
            result = subprocess.run([sys.executable, str(root / 'install.py'), '--dry-run'], cwd=root,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(json.loads(result.stdout)), 1)
            self.assertFalse((root / '__pycache__').exists())
            verify_bundle(root)


if __name__ == '__main__': unittest.main()

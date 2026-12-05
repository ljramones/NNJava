from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gpu_packages import reserved_declarations


class GpuPackageOwnershipTest(unittest.TestCase):
    def test_checks_production_and_test_declarations_in_every_module(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            expected = []
            for scope, module, declaration in [
                ("main", "nnjava-nn", "package org.dynamisengine.gpu;"),
                ("test", "examples/consumer", "package org. /* owner */ dynamisengine\n .gpu.kernels;"),
            ]:
                source = root / module / "src" / scope / "java" / "package-info.java"
                source.parent.mkdir(parents=True)
                source.write_text(declaration)
                expected.append(source.relative_to(root))
            self.assertCountEqual(reserved_declarations(root), expected)

    def test_only_package_declarations_reserve_the_namespace(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "src/main/java/Example.java"
            source.parent.mkdir(parents=True)
            source.write_text('''/* package org.dynamisengine.gpu; */
package org.dynamisengine.gpuhelper;
import org.dynamisengine.gpu.api.compute.GpuDevice;
class Example {
    String example = """
        package org.dynamisengine.gpu.test;
        """;
}
''')
            self.assertEqual(list(reserved_declarations(root)), [])


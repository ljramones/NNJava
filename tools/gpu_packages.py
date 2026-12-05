"""Check Java source declarations across NNJava modules and examples."""
import re

# Ignore comments and literals, including package examples inside Javadoc and text blocks.
NON_CODE = re.compile(r'//[^\n]*|/\*.*?\*/|"""(?:\\.|(?!""").)*"""|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S)
RESERVED = re.compile(r'\bpackage\s+org\s*\.\s*dynamisengine\s*\.\s*gpu\s*[.;]')


def reserved_declarations(root):
    for scope in ("main", "test"):
        for source in root.glob(f"**/src/{scope}/**/*.java"):
            if RESERVED.search(NON_CODE.sub(" ", source.read_text(encoding="utf-8"))):
                yield source.relative_to(root)


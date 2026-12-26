"""Shared release inventory, staging, integrity and installation contracts (standard library only)."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import xml.etree.ElementTree as ET
import zipfile

NS = "{http://maven.apache.org/POM/4.0.0}"
ET.register_namespace("", NS[1:-1])


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def coordinates(path):
    root = ET.parse(path).getroot()
    return (root.findtext(NS + "groupId") or root.findtext(NS + "parent/" + NS + "groupId"),
            root.findtext(NS + "artifactId"),
            root.findtext(NS + "version") or root.findtext(NS + "parent/" + NS + "version"))


def load_manifest(root):
    root = Path(root)
    data = json.loads((root / "release/manifest.json").read_text())
    if data.get("schema") != 1 or coordinates(root / "pom.xml") != (data["group"], "nnjava-parent", data["development_version"]):
        raise ValueError("Release manifest differs from project coordinates")
    artifacts = {item["artifact"]: item for item in data["artifacts"]}
    if len(artifacts) != len(data["artifacts"]) or set(artifacts) & set(data["excluded_development_artifacts"]):
        raise ValueError("Duplicate or development-only artifacts in distribution")
    edges = {}
    for name, item in artifacts.items():
        directory = root / item["directory"]
        pom = ET.parse(directory / "pom.xml").getroot()
        if coordinates(directory / "pom.xml") != (data["group"], name, data["development_version"]):
            raise ValueError(f"Uncoordinated artifact: {name}")
        if pom.findtext(NS + "packaging", "jar") != item["packaging"]:
            raise ValueError(f"Packaging mismatch: {name}")
        if item["packaging"] == "jar":
            descriptor = (directory / "src/main/java/module-info.java").read_text()
            found = re.search(r"\bmodule\s+([\w.]+)\s*\{", descriptor)
            if not found or found.group(1) != item["jpms"]:
                raise ValueError(f"JPMS name mismatch: {name}")
        edges[name] = {dep.findtext(NS + "artifactId") for dep in pom.findall(NS + "dependencies/" + NS + "dependency")
                       if dep.findtext(NS + "groupId") == data["group"]
                       and dep.findtext(NS + "scope", "compile") not in ("test", "provided")}
    bom = ET.parse(root / "nnjava-bom/pom.xml").getroot()
    managed = {dep.findtext(NS + "artifactId") for dep in bom.findall(NS + "dependencyManagement/" + NS + "dependencies/" + NS + "dependency")
               if dep.findtext(NS + "groupId") == data["group"] and dep.findtext(NS + "artifactId") in set(artifacts) | set(data["excluded_development_artifacts"])}
    if managed != {name for name, item in artifacts.items() if item["packaging"] == "jar"}:
        raise ValueError("Public BOM differs from the distributed JAR inventory")
    for name, forbidden in data["runtime_isolation"].items():
        pending, reached = [name], set()
        while pending:
            current = pending.pop()
            if current not in reached:
                reached.add(current); pending.extend(edges.get(current, set()))
        if reached & set(forbidden):
            raise ValueError(f"Runtime dependency isolation violated: {name}: {sorted(reached & set(forbidden))}")
    properties = ET.parse(root / "pom.xml").getroot().find(NS + "properties")
    if ET.parse(root / "pom.xml").getroot().findtext(NS + "parent/" + NS + "version") != data["dependencies"]["parent"]:
        raise ValueError("Parent pin differs from release manifest")
    bom_properties = bom.find(NS + "properties")
    for key, prop in [("vectrix", "vectrix.version"), ("dynamisgpu", "dynamisgpu.version"),
                      ("dynamismlkernels", "dynamismlkernels.version"), ("burrtoken", "burrtoken.version"),
                      ("jackson", "jackson.version")]:
        if properties.findtext(NS + prop) != data["dependencies"][key] or bom_properties.findtext(NS + prop) != data["dependencies"][key]:
            raise ValueError(f"Dependency pin differs from manifest: {key}")
    return data


def check_version(version, manifest):
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:-[A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)*)?", version) or "SNAPSHOT" in version:
        raise ValueError("Use an explicit non-SNAPSHOT release/candidate version")
    if "-" not in version and any(gate["required_for_final"] and gate["status"] != "closed" for gate in manifest["open_gates"]):
        raise ValueError("Final release blocked by open acceptance gates; prepare a prerelease candidate")


def rewrite_versions(root, version, manifest, source_commit=None):
    """Rewrite only NNJava coordinate contexts in an isolated copy; upstream/example versions stay intact."""
    root = Path(root); old = manifest["development_version"]
    names = {item["artifact"] for item in manifest["artifacts"]} | {"nnjava-integration-tests", "nnjava-benchmarks"}
    changed = []
    for path in sorted(root.rglob("pom.xml")):
        tree = ET.parse(path); project = tree.getroot(); dirty = False
        nodes = [project] if coordinates(path)[0] == manifest["group"] and project.findtext(NS + "artifactId") in names else []
        parent = project.find(NS + "parent")
        if parent is not None and parent.findtext(NS + "groupId") == manifest["group"] and parent.findtext(NS + "artifactId") in names:
            nodes.append(parent)
        nodes += [dep for dep in project.iter(NS + "dependency") if dep.findtext(NS + "groupId") == manifest["group"] and dep.findtext(NS + "artifactId") in names]
        for node in nodes:
            field = node.find(NS + "version")
            if field is not None and field.text == old:
                field.text = version; dirty = True
        field = project.find(NS + "properties/" + NS + "nnjava.version")
        if field is not None and field.text == old:
            field.text = version; dirty = True
        if path == root / "pom.xml" and source_commit:
            project.find(NS + "scm/" + NS + "tag").text = source_commit; dirty = True
        if dirty:
            ET.indent(tree, space="    "); tree.write(path, encoding="utf-8", xml_declaration=True)
            changed.append(path.relative_to(root).as_posix())
    staged = dict(manifest, source_development_version=old, development_version=version, candidate_version=version)
    (root / "release/manifest.json").write_text(json.dumps(staged, indent=2) + "\n")
    load_manifest(root)
    return changed


def safe_relative(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name or str(path) != name:
        raise ValueError(f"Invalid bundle path: {name}")
    return path


def write_checksums(directory):
    directory = Path(directory)
    entries = sorted(p for p in directory.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (directory / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.relative_to(directory).as_posix()}\n" for p in entries))


def verify_bundle(directory):
    directory = Path(directory).resolve(); expected = {}
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not match: raise ValueError("Invalid checksum record")
        checksum, name = match.groups(); safe_relative(name)
        if name in expected: raise ValueError("Duplicate checksum path")
        path = directory / name
        if path.is_symlink() or not path.resolve().is_relative_to(directory) or not path.is_file() or digest(path) != checksum:
            raise ValueError(f"Bundle integrity failure: {name}")
        expected[name] = checksum
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file() and p.name != "SHA256SUMS"}
    if set(expected) != actual: raise ValueError("Unindexed or missing bundle files")
    required = {"build-info.json", "compatibility.json", "LICENSE", "README.md", "install.py", "release_support.py", "source.zip"}
    if not required <= actual: raise ValueError("Required release metadata/source is missing")
    info = json.loads((directory / "build-info.json").read_text())
    if info.get("schema") != 1: raise ValueError("Unknown bundle schema")
    manifest = json.loads((directory / "compatibility.json").read_text())
    check_version(info["version"], manifest)
    inventories = {item["artifact"]: item for item in info["artifacts"]}
    if len(inventories) != len(info["artifacts"]) or set(inventories) != {a["artifact"] for a in manifest["artifacts"]}:
        raise ValueError("Distribution inventory differs from compatibility manifest")
    for name, item in inventories.items():
        prefix = f"maven/{manifest['group'].replace('.', '/')}/{name}/{info['version']}/{name}-{info['version']}"
        suffixes = [".pom"] if item["packaging"] == "pom" else [".pom", ".jar", "-sources.jar", "-javadoc.jar"]
        if set(item["files"]) != {prefix + suffix for suffix in suffixes} or not set(item["files"]) <= actual:
            raise ValueError(f"Artifact files missing or misversioned: {name}")
        if coordinates(directory / (prefix + ".pom")) != (manifest["group"], name, info["version"]):
            raise ValueError(f"Maven coordinates differ from bundle: {name}")
        for node in ET.parse(directory / (prefix + ".pom")).iter(NS + "version"):
            if node.text and "SNAPSHOT" in node.text: raise ValueError(f"Snapshot in published POM: {name}")
        if item["packaging"] == "jar":
            with zipfile.ZipFile(directory / (prefix + ".jar")) as jar:
                if jar.read("META-INF/LICENSE") != (directory / "LICENSE").read_bytes():
                    raise ValueError(f"Packaged license differs: {name}")
                if "module-info.class" not in jar.namelist(): raise ValueError(f"Missing explicit JPMS descriptor: {name}")
                if int.from_bytes(jar.read("module-info.class")[6:8], "big") != manifest["java_release"] + 44:
                    raise ValueError(f"Class file target differs: {name}")
                properties = jar.read(f"META-INF/maven/{manifest['group']}/{name}/pom.properties").decode()
                if f"version={info['version']}" not in properties.splitlines(): raise ValueError(f"Embedded artifact version differs: {name}")
            with zipfile.ZipFile(directory / (prefix + "-sources.jar")) as jar:
                if "module-info.java" not in jar.namelist(): raise ValueError(f"Missing module sources: {name}")
            with zipfile.ZipFile(directory / (prefix + "-javadoc.jar")) as jar:
                if "index.html" not in jar.namelist(): raise ValueError(f"Missing API documentation: {name}")
    return info


def write_zip(destination, entries):
    """Stable paths, timestamps and modes for identical input payloads."""
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, path in sorted(entries):
            safe_relative(name)
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED; info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(info, Path(path).read_bytes())


def extract_zip(archive, destination):
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        seen = set()
        for item in source.infolist():
            name = item.filename.rstrip("/"); safe_relative(name)
            if name in seen or stat.S_ISLNK(item.external_attr >> 16): raise ValueError("Duplicate/link entry in ZIP")
            seen.add(name); target = destination / name
            if item.is_dir(): target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(source.read(item))


def install_commands(bundle, info, repository=None, settings=None, maven="mvn"):
    bundle = Path(bundle).resolve(); commands = []
    for item in info["artifacts"]:
        files = {Path(p).name: bundle / p for p in item["files"]}
        stem = f"{item['artifact']}-{info['version']}"
        command = [maven, "-B", "-q"]
        if settings: command += ["-s", str(Path(settings).resolve())]
        if repository: command += ["-Dmaven.repo.local=" + str(Path(repository).resolve())]
        command += ["org.apache.maven.plugins:maven-install-plugin:3.1.4:install-file", "-DgeneratePom=false",
                    "-DpomFile=" + str(files[stem + ".pom"])]
        if item["packaging"] == "pom": command += ["-Dfile=" + str(files[stem + ".pom"]), "-Dpackaging=pom"]
        else: command += ["-Dfile=" + str(files[stem + ".jar"]), "-Dsources=" + str(files[stem + "-sources.jar"]), "-Djavadoc=" + str(files[stem + "-javadoc.jar"])]
        commands.append(command)
    return commands

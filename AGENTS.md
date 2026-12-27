# Repository Guidelines

## Project Structure & Module Organization

This repository is an initial scaffold: `README.md` contains a placeholder, and no source code, tests, assets, or build
configuration are present yet. Update the README as functionality is introduced. For new implementation, use clear
directories such as `src/`, `tests/`, and `assets/` where appropriate; create them only when needed. Keep related code
together and document the chosen layout.

## Build, Test, and Development Commands

No build, run, or test commands are configured. When adding a toolchain, document prerequisites and exact commands in
`README.md` alongside the configuration files.

Current repository checks:

- `git status --short`: inspect pending changes before committing.
- `git diff --check`: detect whitespace errors in tracked changes.
- `git diff --stat`: review the scope of tracked changes.

These checks do not build or test application behavior. Review newly created files separately until they are staged.

## Coding Style & Naming Conventions

No language-specific style, formatter, or linter has been established. Match existing conventions once implementation
begins, and adopt the chosen language's standard tooling through checked-in configuration. Use consistent indentation
within each file, descriptive identifiers, and filenames that reflect purpose. For Markdown, use descriptive headings,
fenced code blocks for multiline examples, and concise instructions.

## Testing Guidelines

No test framework or coverage requirement currently exists. Introduce automated tests with the first executable
functionality, document how to run them, and follow the selected framework's test naming conventions. Cover expected
behavior, boundary cases, and failure paths. Include a regression test when fixing a reproducible defect.

## Commit & Pull Request Guidelines

Git history currently contains only `initial`, so no established commit convention can be inferred. Use short,
imperative subjects, such as `Add training data loader`, and keep commits focused.

Pull requests should describe the change, explain its purpose, link relevant issues, and report validation performed.
State explicitly when tests cannot run or tooling is not yet configured. Update documentation whenever setup, commands,
or repository structure changes.

## Recoverable checkpoints for commissioned work

1. **Commit on a dedicated branch.** For each commission that changes repository files, use a dedicated branch for the work. Before handoff, review the diff, stage only the intended files and commit completed work. Preserve unrelated edits and other contributors’ work. Record the base, branch, commit and tree IDs, validation performed and outstanding issues. Read-only work needs no empty commit.

2. **Push a recoverable checkpoint when permitted.** Push the reviewed commit to its dedicated branch on the verified GitHub remote before declaring completion, even while architectural acceptance is pending. Keep unfinished or unaccepted work off default and release branches. A checkpoint grants no merge, release or deployment approval. Check destination visibility, newly reachable history, sensitive material and CI effects before pushing. Respect explicit no-commit or no-push instructions, private work, disabled remotes, protected workloads and repository rules. Do not bypass restrictions through another clone. If publication is restricted, preserve an authorized private recovery copy where possible and report what remains local, unverified or deferred.

3. **Verify recovery independently.** Read back the exact remote ref, fetch it into a fresh independent repository without local object sharing, and compare the fetched commit and root tree IDs with the intended local IDs. Verify that intended files can be restored and disclose any external payloads still required. Record the remote, ref, both IDs, verification time and result in the handoff. A successful push alone is insufficient. Report any mismatch or missing recovery evidence explicitly and withhold a verified-backup claim until resolved.

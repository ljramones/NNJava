# Optional BurrToken tokenizer provider

`nnjava-tokenizers-burrtoken` (`org.dynamisengine.nn.tokenizers.burrtoken`) is an optional provider that
encodes text with [BurrToken](https://github.com/ljramones/BurrToken) 2.0.0 and returns the same ordinary
token IDs for a pinned model profile. BurrToken is NNJava's only BPE encoder: the built-in `BytePairTokenizer`
and `TokenizerAssets` loaders encode with it too, and record the definition identity they compute at load. What
this provider adds is pinning: one exact tokenizer file, one exact BurrToken definition and strict control parsing.
Dataset formats, framing and training are unchanged.

## Selecting it

The provider is found through `TokenizerProviders` like the built-in ones, by ID only:

```java
Tokenizer tokenizer = TokenizerProviders.create("burrtoken",
        Map.of("profile", "smollm2-135m", "tokenizer", modelDirectory.resolve("tokenizer.json").toString()));
```

The configuration must be exactly `profile` and `tokenizer`. The provider never infers a profile from a family
name (`smollm` is refused), never falls back to another tokenizer and never loads a file other than the pinned one.
An unknown provider ID fails in `TokenizerProviders`.

The fine-tuning example's training-data route takes the same choice on its command line, and omitting it keeps
the original path:

```bash
python3 tools/survey_token_packing.py --model-dir MODEL --output OUT \
    --tokenizer-provider burrtoken --tokenizer-profile smollm2-135m
```

`PackingSurveyConsumer` and the `prepare` phase of `PretrainedFineTuningConsumer` accept
`--tokenizer-provider ID --tokenizer-profile P`. `DataEfficiencyConsumer` consumes the result as before.
A JPMS application adds `nnjava-tokenizers-burrtoken` to a module path that already holds `burrtoken`, which
`nnjava-tokenizers` requires. Service binding
finds the provider, so no `requires` is needed.

## The SmolLM2-135M profile

| Pin | Value |
| --- | --- |
| Profile | `smollm2-135m`, the model pinned in `tools/pretrained/smollm2-135m.json` (revision 93efa2f0) |
| tokenizer.json SHA-256 | `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` |
| BurrToken definition | `burr.bpe.v1:846a403d451d6bfaaa9accc818c6277c5e02389205170d3a08e0f65272b29f96` |
| BurrToken | `org.dynamisengine:burrtoken:2.0.0`, source `5f89191fe3cada30c327599b179fd2a2f04aced7`, JAR SHA-256 `9d17ff6dbfd8dbecbaad040815b66d820c5384f31f84605a64e792c93e2692e4` |

BurrToken's JSON loader does not read this file's pre-tokenizer sequence. The provider therefore builds the
BurrToken definition from the pinned file in the same way as BurrToken's own SmolLM2 GGUF qualification
fixture: tokens in ID order, the 17 special added tokens as controls, merges in file order and BOS = EOS =
`<|endoftext|>`. It then asks BurrToken to prepare that definition against the pinned identity. The identity was
derived independently, by converting the file with BurrToken's fixture script and loading the GGUF through
BurrToken. A changed file, merge order, token ID or rule is refused with `IDENTITY_MISMATCH`.

BurrToken does the encoding. NNJava's own reading of the same file, through the built-in loader, supplies the
`Vocabulary` and the incremental decoder, so decoding is unchanged. Loading fails unless both agree on every ID's bytes, every
control flag and BOS/EOS.

## Behavior

- **Strict input.** Text containing a byte the vocabulary cannot represent (for SmolLM2, for example U+0004),
  or an unpaired surrogate, is refused with BurrToken's failure code and position. The replaced NNJava
  encoder refused the same texts.
- **Controls.** Specials are parsed only when every special spelling is allowed. A partial allow-list is
  refused, because BurrToken parses controls all-or-none. (The built-in loader accepts a partial allow-list:
  NNJava matches the allowed spellings itself and gives BurrToken only the text between them.) Without parsing, a control spelling is ordinary text.
- **Framing.** BOS is added only on request (never BurrToken's RAW option), and NNJava appends EOS. Sequence
  framing stays with the caller, as everywhere in NNJava.
- **Encoder route.** BurrToken chooses VECTOR when `jdk.incubator.vector` is present and SCALAR otherwise.
  Both routes give identical IDs.
- **Threads.** One loaded tokenizer is immutable and can be shared by workers.

`Tokenizer.provenance()` (an additive default method) reports these keys for the provider. The built-in
tokenizers report `encoder`, `family`, `definition_id`, `encoder_path` and `normalization`.
- `provider`, `profile`, `library`, `library_version` and its source (`package` on the class path, `jar-manifest` on the module path);
- `library_artifact_sha256` and `library_source_revision` of the JAR actually loaded;
- `definition_id`, `tokenizer_file_sha256`, `encoder_path` and the options.

BurrToken 2.0.0's own `libraryVersion()` is empty inside a named or automatic module, because Java defines a
package's Implementation-Version only on the class path. The provider then reads the loaded JAR's manifest.

## Dataset compatibility

The IDs are the IDs NNJava's replaced encoder produced. Token corpora, packed and supervised datasets and their identities
do not depend on which provider encoded the text.

In the fine-tuning route, choosing the provider adds one key, `data.tokenizer`, holding the provenance above.
The key also records the framing and a `token_ids_sha256`, computed over the source IDs: one line
`split TAB id TAB prompt-ids TAB response-ids LF` per example, with decimal IDs separated by commas.

- Legacy data, which has no `data.tokenizer`, is read exactly as before. Legacy preparation output is byte-identical.
- Data that carries the record is refused when its IDs no longer match the hash, or when its `tokenizer_sha256`
  differs from the recorded file. This catches stale or edited prepared data.

## Evidence

The always-on tests cover:
- registration and exact configuration;
- pins, tampered files, merges, IDs and rules;
- strictness, BOS/EOS and specials;
- decoder and provenance;
- parallel determinism, run on an invented SmolLM2-shaped file.

With `-Dnnjava.smollm2.tokenizer=PATH`, more tests run on the real pinned file. NNJava's own encoder has been
removed, so its output survives as a frozen fixture: the oracle exchange file written at d5203c2, when both encoders
agreed on every input. With `-Dnnjava.legacy.exchange=PATH` naming it (pinned by SHA-256 `cf31d918…`),
`FrozenEncoderParityTest` requires both the built-in loader and this provider to reproduce it exactly: 4,132 inputs,
plain and with every control parsed, and 360 refusals. `SmolLm2ParityTest` compares the provider with the built-in
loader over the same inputs and six framing modes. It also checks
byte reconstruction and the raw-piece table, and writes an exchange file for an independent oracle such as
Hugging Face `tokenizers`. `SmolLm2TrainingDataParityTest` checks the following stages:
- token documents, including parallel, repeated and reversed ingestion;
- `TokenCorpus` identity and reopen;
- every batch field of every packed and supervised row;
- loss and one AdamW update with byte-identical checkpoints.

## Promotion and rollback

The provider is opt-in per application and per run. Promoting it means passing the provider ID. Rolling it back
means omitting the ID, or removing the adapter JAR from the runtime graph (BurrToken itself is now required by
`nnjava-tokenizers`). Nothing else changes, and data prepared
with it remains readable by the default path because the IDs are the same.

A new BurrToken release, or another profile, needs its own pins and a new parity run. A silent substitution is
refused. The dynamic tokenization phases in the [roadmap](roadmap.md) build on this ordinary-ID parity; the
provider itself plans nothing, groups nothing and adds no merges.

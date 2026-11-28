# Local text inference workflow

`nnjava-inference` / `org.dynamisengine.nn.inference` combines the optional
pretrained, tokenizer and generation APIs. It adds no concrete CPU/GPU provider,
training, data or network dependency. Applications explicitly add their provider.
Vectrix 4.1.0, DynamisGPU 1.14.1 and Java 25 remain the supported baseline.

## Load, tokenize and stream

```java
try (var context = ExecutionContext.cpu();
     var text = TextModel.builder()
         .safetensors(Path.of("/models/smollm2"))
         .tokenizer(Path.of("/models/smollm2/tokenizer.json"),
                    TokenizerAssets.Options.gpt2())
         .contextLength(1024)
         .build(context);
     var session = text.generation()
         .hostSampling()
         .sampling(s -> s.temperature(0))
         .maxNewTokens(64)
         .build()) {
    var result = session.generate("The capital of France is", chunk -> {
        System.out.print(chunk.text());
        return GenerationSession.Decision.CONTINUE;
    });
    System.out.println(result.reason());
}
```

Use `.gguf(path)` for the [standard Llama GGUF profile](quantized-inference.md).
For a supplied GPU context, select `.providerSampling()` and optionally
`.inferenceOptions(InferenceOptions.pagedFp16())` or
`InferenceOptions.pagedFp16().withRecordedDecode()`.
Provider sampling preserves device logits and token feedback. It fails when the
requested sampling policy is unsupported; it never switches to host sampling.
`.hostSampling()` intentionally reads logits and uses Vectrix host sampling.
Exact GPU mode supports greedy device selection (`temperature(0)`); stochastic
device sampling requires throughput mode.
Every session requires this choice explicitly, including CPU sessions.

`TextModel.builder().model(existingModel).tokenizer(existingTokenizer).build()`
borrows both objects. The model must already be in evaluation mode; its mode is
never changed implicitly. Direct `TextGenerationSession.builder()` composition
also accepts the existing host/tensor autoregressive model interfaces.

## Compatibility and prompt policy

The builder checks model/tokenizer vocabulary sizes and known checkpoint BOS/EOS
IDs before loading weights. `.tokenizerSha256(expectedHex)` optionally pins the
external tokenizer file before parsing. The application supplies a tokenizer
whose entire token-to-ID mapping matches the checkpoint; matching vocabulary
sizes and control IDs alone cannot prove that. The reference consumer checks the
tokenizer against the pinned model manifest as well.

File loading supports the existing checked ByteLevel BPE JSON subset. Unsupported
normalizers, tokenizer templates and SentencePiece variants fail explicitly.
`TokenizerAssets.Options.gpt2()` is an explicit GPT-2 control-token choice, not a
general default for arbitrary model families. No embedded GGUF tokenizer, chat
template, BOS or padding behavior is inferred.

Prompts use `EncodeOptions.plain()` by default. Select
`.encodeOptions(EncodeOptions.plain().withBos())` when appropriate. Missing or
unknown configured controls fail preflight. Prompt tokens plus the full requested
generation budget must fit the selected model capacity; empty encoded prompts
fail. Setting BOS permits an empty string when it encodes to a valid prompt.

## Stops, Unicode and cancellation

- Checkpoint EOS IDs stop generation by default; when absent, the explicitly
  configured tokenizer EOS is used. `.stopOnEos(false)` disables this addition.
  `.stopTokenIds(...)`, `.stopSequence(...)`, `.minNewTokens(...)` and a listener
  returning `Decision.STOP` use the existing generation semantics.
- Stop tokens/sequences are included in result IDs. Decoding skips special tokens
  by default; `.decodeOptions(new DecodeOptions(false))` exposes their spellings.
  Stop sequences are token sequences, not arbitrary substring matching.
- Each committed token emits a chunk containing its ID, index and newly decoded
  text. Chunks may be empty when a UTF-8 character spans multiple tokens. A final
  terminal chunk has ID `-1`, index equal to the generated count, and any decoder
  tail. Concatenating **all** chunk text equals `result.text()`.
- A terminal callback's decision cannot change the completed stop reason. It is
  emitted once for successful calls, including cancellation/zero-token results.
  Cancellation in the middle of UTF-8 may flush a replacement character.
- `session.cancel()` is the only cross-thread method. Cancellation is observed
  between completed model calls; it does not interrupt an in-flight GPU kernel.
  It applies to the current or next request and is consumed by that call. Each
  request has a fresh sampler, cursor, cache and decoder, including after cancel.
- Callback/decoder/model exceptions propagate with cleanup. Failed calls do not
  emit a fabricated terminal event. Callbacks cannot reenter generation or close
  their running session/text model. The model may be unusable after a backend
  failure; an ordinary callback exception does not poison a healthy context.

## Ownership and executable checks

The text model owns models/tokenizers loaded from paths and borrows supplied
objects. It always borrows the execution context. Sessions borrow their text
model; closing the text model also closes forgotten idle sessions. Close in order:
session, text model, context. Closing never closes borrowed model/tokenizer/context
objects. Caller-supplied assets must remain stable during loading.

The examples module provides a local executable; it needs compatible weights and
tokenizer assets already on disk:

```sh
mvn install
mvn -f nnjava-examples/pom.xml exec:java \
  -Dexec.args='text-inference safetensors /models/smollm2 /models/smollm2/tokenizer.json "The capital of France is"'
mvn -f examples/pom.xml -Pgpu verify
python3 tools/verify_module_consumers.py --gpu-metal
```

The independent `examples/text-consumer` resolves the optional workflow without
training/data modules. Its GPU path omits the CPU provider. Real-model acceptance
also checks token IDs, streaming equality, stop conditions, cross-thread cancel,
reuse and tensor allocation cleanup. Existing numerical reference gates remain
unchanged; this facade delegates numerical work to the established APIs.

[Verification results](text-workflow-validation-2026-11-28.md) record the pinned
real-model CPU/Metal workflow checks and the resolved artifact hashes.

[Context and storage limits](inference-memory.md) add preflight plans, weight/cache/
logit budgets, token caps and explicit per-tensor allocation policies.

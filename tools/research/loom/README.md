# LoomPythia research inference adapter

The Step 24 source, protocol and attribution were preserved in the DynamisGPU evidence release.
Download the measurements and inputs under `docs/evidence/benchmarks-1.15-step24/loomport/`.
[Evidence and checksum](https://github.com/ljramones/DynamicGPU/releases/tag/evidence-1.15)

This standalone JDK 25 program loads the released LoomPythia-2.8B BF16 checkpoint with NNJava’s existing mapped safetensors reader. The Java graph implements both vector and matrix memory, strict-past rectangular attention, FP32 vocabulary output, transactional append, and independently forkable sessions. It uses ATen tensor primitives through JNI for numerical reference on macOS CPU and Apple MPS. Java is the graph owner. The native binding implements tensor primitives through the installed PyTorch libraries. The NNJava distribution and regular Maven build have no PyTorch dependency.

The cache keeps each layer’s accumulated keys and values and one copied previous-position matrix. A slow research append concatenates rather than page-allocating the new keys and values. Forks retain immutable state until the next append. For this checkpoint the logical cache holds 320 KiB of previous-position matrices plus 360 KiB per occupied token. The 2,048-token capacity and trained configuration are explicit. This prototype has one sequence per session and contiguous position IDs.

Build on a macOS host with the selected PyTorch 2.11 installation, a C++17 compiler, JDK 25 and the Jackson core JAR used by nnjava-formats.

```sh
python3 tools/research/loom/build.py --out /tmp/loom-build --torch /opt/homebrew/lib/python3.14/site-packages/torch --jackson /path/to/jackson-core.jar
```

The build writes the Java command prefix to `java.json`. A Java caller can construct `new LoomReference(Path.of("model.safetensors"), true)` for MPS, open a session, then call `append(tokenIds, selectedRows)`. Each selected row returns the full 50,304 logits. Use a separate managed session for each user. Close session(s) before the model. Do not share the model across threads.

The verification scripts use Python Transformers 5.19.0 with the same pinned model, the archived Sherlock Holmes text and 2,048 frozen token IDs. The research campaign runs the CPU oracle, MPS calibration, Java CPU/MPS parity, and timing as serial stages under the machine benchmark lock. Full score vectors and per-layer arrays belong in the local raw evidence directory. See `protocol.md` for gates. [Pinned released checkpoint and author implementation](https://huggingface.co/Caiyun-AI/LoomPythia-2.8B/tree/be28d5dc2f8754bca698e0685fb560b4b07bd53d)


A clean reproduction can use the same output root for building and verification.

```sh
python3 tools/research/loom/build.py --out /tmp/loom-study/build --torch /opt/homebrew/lib/python3.14/site-packages/torch --jackson /path/to/jackson-core.jar
python3 tools/research/loom/verify/run_suite.py --out /tmp/loom-study --loom /checkpoints/loom --pythia /checkpoints/pythia --book /data/pg1661.txt --python /path/to/transformers-python
```

Every stage records a separate attempt and exit status under an advisory lock shared with the DynamisGPU hardware suites. Use the archived corpus and pinned snapshots to reproduce the recorded numbers. Sparse readbacks during correctness runs cover every vocabulary score on each selected row. Timed trials include first logits followed by a full readback at every advancing position.

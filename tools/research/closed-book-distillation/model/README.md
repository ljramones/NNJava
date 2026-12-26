# Step 27 adapter and inference harness

This pilot attaches a trainable low-rank branch to the final vocabulary projection of the same frozen Llama 3.1 8B Instruct Q4_K_M GGUF and qualified PACKED NNJava runtime used in Step 26. One process owns all Metal inference in each phase.

For the student, the qualified Metal graph first emits its normal full-vocabulary FP32 logits. Before the teacher session can overwrite device scratch, one additional transfer captures the 4,096 post-final-RMSNorm FP16 values passed to the Q6_K vocabulary head. Java converts those exact half values to FP32. Given that vector h, the trained logits are

    base_logits + B (A h / sqrt(4096))

A has eight rows and 4,096 columns. B has 128,256 rows and eight columns. There are 1,058,816 supervised FP32 parameters. Each training process recreates the same standard Gaussian A using Java Random with seed 27001. B starts at zero. The untouched parent, source teacher and NNJava transformer weights are frozen. Reference and learner sessions maintain separate caches and feed the same emitted token at each advancing position. A new session starts at each question and after an early end-of-generation restart during training. The adapter has no direct access to source tokens or document IDs beyond the original student hidden features.

The teacher sees the source text in the reference field of its chat prompt. The student sees the same system message, case ID and question with an empty reference marker. Student and teacher distributions use an untempered full-vocabulary softmax in FP64. The optimizer minimizes forward KL from teacher to student at every loss-bearing position. Each B coefficient receives the residual (student probability minus teacher probability) times its projected feature. That residual is also propagated through B to A. The model computes JSD in natural logarithms at every training position. The ordinary arm always uses the student's greedy token. The position arm takes the teacher at position zero of each new rollout. The adaptive arm takes the teacher when JSD meets the threshold. All choices use unrestricted greedy argmax and include terminal tokens.

Each teaching-row exposure has the same loss-position quota in every arm. An early end-of-generation consumes a position. If the quota has a remainder, both sessions start again on the same teaching prompt. A quota boundary may truncate the last rollout. Repetitions yield actual additional prompt-prefill work, which is charged to that arm. The gradient over the row is divided by the number of loss positions, and one Adam update is made after the row (beta1 0.9, beta2 0.999, epsilon 1e-8, no weight decay, rank 8). FP32 factors, gradients and optimizer moments accumulate in the Java host. The main rule, update budget and sole eligible final checkpoint are in control/method.json. The separate development adapter only demonstrates fitting and cold reload.

Each adapter.bin contains five big-endian int32 header fields and the two parameter arrays in big-endian FP32 row-major order. Header fields are magic 0x53323741, width, vocabulary size, rank and completed update count. This is an inference checkpoint. The development reload check compares all output-logit hashes with the in-process post-fit answer, using new sessions and a new JVM.

## Reproduction

The Step 26 runtime manifest and local GGUF/jars it identifies are required for Metal execution. Running prepare.py verifies all artifact hashes, compiles with JDK 25 and tests learning on a tiny controlled vector. Instrumentation reads the shared normalization scratch by field name from precisely the original package. Frozen bridge runs compare full-vocabulary parent and teacher logits against Step 26.

The submitted Java command, environment-independent class hashes, row order and serialized prompts are archived with each phase. The operating system measures peak process RSS and memory footprint. One benchmark lock covers every GPU phase. Each training row records prefills, decode calls, hidden readbacks, per-row wall time, selections, losses and optimizer time. The cost of full-vocabulary host transfers, FP64 normalization, audit hashes, host-side adapter computation and the JVM is included. Timing does not estimate GPU-native adapter training throughput.

To check the final run with Python 3.10 or newer and the locally pinned GGUF:

    python3 -B model/audit_training.py --runs runs --gguf /path/to/pinned.gguf --out /tmp/step27-training-audit.json

The ledger checks can also run without model weights. Omit --gguf to skip the additional direct comparison of sample Q6_K vocabulary rows and the captured student hidden state. The local GGUF comparison decodes the original GGML Q6_K bytes independently and forms a double-precision scalar dot product. AdapterGradientTest.java checks all 30 analytic derivatives of both nonzero factors on a separate tiny full-vocabulary example by central finite differences.

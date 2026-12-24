package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * Fast-weight memories: a matrix state {@code S} [batch,heads,keyFeatures,valueFeatures] written once per token and
 * read after the write as {@code o_t = S_tᵀ q_t}. Queries and keys are [batch,heads,time,keyFeatures] (apply any
 * feature map or normalization first) and values [batch,heads,time,valueFeatures]. Step sizes {@code β}, ridge
 * shrinkage {@code λ} and decays {@code α} are per-token inputs, [batch,heads,time,1], produced by the caller's model;
 * {@link Rule#FALCON_2} and {@link Rule#FALCON_2A} take {@code β} per value channel, [batch,heads,time,valueFeatures],
 * and {@link Rule#GATED_LINEAR} takes {@code α} per key channel, [batch,heads,time,keyFeatures].
 *
 * <ul>
 * <li>{@link Rule#LINEAR}: {@code S_t = S_{t−1} + k_t v_tᵀ}, unnormalized linear attention.</li>
 * <li>{@link Rule#GATED_LINEAR}: gated linear attention (Yang, Wang, Shen, Panda and Kim, 2024),
 * {@code S_t = Diag(α_t) S_{t−1} + k_t v_tᵀ} with {@code α_t ∈ (0,1)} per key channel; the gate's parametrization
 * ({@code σ(x W₁ W₂ + b)^{1/τ}} in the paper) is the caller's.</li>
 * <li>{@link Rule#DELTA}: DeltaNet (Schlag, Irie and Schmidhuber, 2021),
 * {@code S_t = S_{t−1} − β_t k_t (S_{t−1}ᵀ k_t − v_t)ᵀ}.</li>
 * <li>{@link Rule#GATED_DELTA}: Gated DeltaNet (Yang, Kautz and Hatamizadeh, 2024),
 * {@code S_t = α_t (I − β_t k_t k_tᵀ) S_{t−1} + β_t k_t v_tᵀ}.</li>
 * <li>Falcon (Zhang et al., "Fast Weight Attention for Continual Learning", 2026, section 4) pairs the previous key with
 * the current value, {@code x_t = k_{t−1}}, {@code y_t = v_t}, with {@code x_1 = 0} and {@code η_1 = 0}, and
 * residual {@code r_t = y_t − S_{t−1}ᵀ x_t}:
 * {@link Rule#FALCON_1} {@code S_t = (1 − η_t λ_t) S_{t−1} + η_t x_t r_tᵀ},
 * {@link Rule#FALCON_2} {@code S_t = S_{t−1}(I − λ_t Diag(η_t)) + x_t (η_t ⊙ r_t)ᵀ}, both with
 * {@code η = β / (‖x_t‖² + λ_t + ε)}; {@link Rule#FALCON_1A} and {@link Rule#FALCON_2A} write {@code y_t} in place of
 * {@code r_t}, with the same step sizes ({@code E_t = ‖x_t‖²}). Falcon-3's sliding-window update is not included.</li>
 * </ul>
 *
 * <p>The scan runs token by token through differentiable operations, so it trains as written; it is the reference
 * form, not a chunk-parallel kernel. {@link State} carries {@code S} (and Falcon's previous key) across calls.
 */
public final class FastWeightMemory {
    private FastWeightMemory() {
    }

    public enum Rule {
        LINEAR, GATED_LINEAR, DELTA, GATED_DELTA, FALCON_1, FALCON_2, FALCON_1A, FALCON_2A;

        boolean falcon() {
            return this == FALCON_1 || this == FALCON_2 || this == FALCON_1A || this == FALCON_2A;
        }

        boolean perChannel() {
            return this == FALCON_2 || this == FALCON_2A;
        }
    }

    /** The memory between calls. Close it to release the state. */
    public static final class State implements AutoCloseable {
        private final Rule rule;
        private final float epsilon;
        private Tensor memory, previousKey;
        private long length;

        /** {@code epsilon} is Falcon's step-size stabilizer ε ≥ 0; other rules ignore it. */
        public State(Rule rule, float epsilon) {
            if (rule == null || !(epsilon >= 0) || !Float.isFinite(epsilon)) {
                throw new IllegalArgumentException("Invalid fast-weight rule");
            }
            this.rule = rule;
            this.epsilon = epsilon;
        }

        public long length() {
            return length;
        }

        /**
         * Writes and reads each step in order and returns the outputs [batch,heads,time,valueFeatures].
         *
         * @param beta  β per token (per value channel for Falcon-2/2A); null for LINEAR and GATED_LINEAR
         * @param gate  λ for Falcon, α for GATED_DELTA and GATED_LINEAR (per key channel), null otherwise
         */
        public Tensor scan(Tensor query, Tensor key, Tensor value, Tensor beta, Tensor gate) {
            Shape q = query.shape(), k = key.shape(), v = value.shape();
            if (q.rank() != 4 || !q.equals(k) || v.rank() != 4 || v.dimension(2) != q.dimension(2)
                    || v.dimension(0) != q.dimension(0) || v.dimension(1) != q.dimension(1)
                    || (rule == Rule.LINEAR || rule == Rule.GATED_LINEAR) != (beta == null)
                    || (rule.falcon() || rule == Rule.GATED_DELTA || rule == Rule.GATED_LINEAR) != (gate != null)) {
                throw new IllegalArgumentException("Invalid fast-weight inputs for " + rule);
            }
            long time = q.dimension(2);
            Tensor[] outputs = new Tensor[Math.toIntExact(time)];
            try {
                if (memory == null) {
                    memory = query.context().full(Shape.of(q.dimension(0), q.dimension(1), q.dimension(3), v.dimension(3)), 0f);
                }
                for (int t = 0; t < time; t++) {
                    try (Tensor qt = Ops.slice(query, 2, t, t + 1); Tensor kt = Ops.slice(key, 2, t, t + 1);
                         Tensor vt = Ops.slice(value, 2, t, t + 1);
                         Tensor bt = beta == null ? null : Ops.slice(beta, 2, t, t + 1);
                         Tensor gt = gate == null ? null : Ops.slice(gate, 2, t, t + 1)) {
                        Tensor next = write(kt, vt, bt, gt);
                        if (next != null) {
                            memory.close();
                            memory = next;
                        }
                        if (rule.falcon()) {
                            if (previousKey != null) {
                                previousKey.close();
                            }
                            previousKey = kt.retain();
                        }
                        outputs[t] = Ops.matmul(qt, memory);
                    }
                    length++;
                }
                return outputs.length == 1 ? outputs[0].retain() : Ops.concat(2, outputs);
            } finally {
                for (Tensor output : outputs) {
                    if (output != null) {
                        output.close();
                    }
                }
            }
        }

        /** The next state, or null when the state is unchanged (Falcon's first step). */
        private Tensor write(Tensor k, Tensor v, Tensor beta, Tensor gate) {
            switch (rule) {
                case LINEAR -> {
                    try (Tensor kT = Ops.transpose(k); Tensor outer = Ops.matmul(kT, v)) {
                        return Ops.add(memory, outer);
                    }
                }
                case GATED_LINEAR -> {
                    try (Tensor kT = Ops.transpose(k); Tensor outer = Ops.matmul(kT, v); Tensor rows = Ops.transpose(gate);
                         Tensor decayed = Ops.multiply(memory, rows)) {
                        return Ops.add(decayed, outer);
                    }
                }
                case DELTA, GATED_DELTA -> {
                    try (Tensor predicted = Ops.matmul(k, memory); Tensor error = Ops.subtract(v, predicted);
                         Tensor step = Ops.multiply(error, beta); Tensor kT = Ops.transpose(k);
                         Tensor update = Ops.matmul(kT, step); Tensor written = Ops.add(memory, update)) {
                        if (rule == Rule.DELTA) {
                            return written.retain();
                        }
                        // α(I − β k kᵀ) S + β k vᵀ = α(S + β k (v − Sᵀk)ᵀ) − (α − 1) β k vᵀ
                        try (Tensor scaled = Ops.multiply(written, gate); Tensor one = k.context().full(Shape.of(), 1f);
                             Tensor complement = Ops.subtract(gate, one); Tensor bv = Ops.multiply(v, beta);
                             Tensor kv = Ops.matmul(kT, bv); Tensor correction = Ops.multiply(kv, complement)) {
                            return Ops.subtract(scaled, correction);
                        }
                    }
                }
                default -> {
                    if (previousKey == null) {
                        return null; // x_1 = 0 and η_1 = 0: nothing is written and nothing shrinks
                    }
                    Tensor x = previousKey;
                    boolean residual = rule == Rule.FALCON_1 || rule == Rule.FALCON_2;
                    try (Tensor squared = Ops.square(x); Tensor energy = Ops.sum(squared, 3, true);
                         Tensor epsilonTensor = k.context().full(Shape.of(), epsilon);
                         Tensor withGate = Ops.add(energy, gate); Tensor denominator = Ops.add(withGate, epsilonTensor);
                         Tensor eta = Ops.divide(beta, denominator);
                         Tensor predicted = residual ? Ops.matmul(x, memory) : null;
                         Tensor target = residual ? Ops.subtract(v, predicted) : v.retain();
                         Tensor shrink = Ops.multiply(eta, gate); Tensor one = k.context().full(Shape.of(), 1f);
                         Tensor keep = Ops.subtract(one, shrink); Tensor kept = Ops.multiply(memory, keep);
                         Tensor scaledTarget = Ops.multiply(target, eta); Tensor xT = Ops.transpose(x);
                         Tensor update = Ops.matmul(xT, scaledTarget)) {
                        return Ops.add(kept, update);
                    }
                }
            }
        }

        @Override
        public void close() {
            try (Tensor a = memory; Tensor b = previousKey) {
                memory = null;
                previousKey = null;
            }
        }
    }
}

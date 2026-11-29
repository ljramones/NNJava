package org.dynamisengine.nn.data;

import org.dynamisengine.nn.runtime.ExecutionContext;

import java.util.*;

/**
 * Stateful deterministic batching; borrows the dataset and owns its ordering state.
 */
public final class DataLoader implements AutoCloseable {
    private final Dataset dataset;
    private final ExecutionContext context;
    private final int batchSize, size;
    private final boolean shuffle, dropLast;
    private final long seed;
    private final SequenceBatching batching;
    private int[] order;
    private SequenceBatching.Plan plan;
    private long epoch;
    private int cursor, batchCursor;
    private boolean closed;

    public DataLoader(ExecutionContext context, Dataset dataset, int batchSize, boolean shuffle, boolean dropLast, long seed) {
        this(context, dataset, batchSize, shuffle, dropLast, seed, 0, 0, false);
    }

    private DataLoader(ExecutionContext context, Dataset dataset, int batchSize, boolean shuffle, boolean dropLast, long seed,
                       long tokenBudget, int lengthBucketSize, boolean dynamicPadding) {
        Objects.requireNonNull(context).ensureOpen();
        Objects.requireNonNull(dataset);
        if (batchSize <= 0 || dataset.size() < 0 || dataset.size() > Integer.MAX_VALUE - 8L) {
            throw new IllegalArgumentException("Invalid loader size/batch size");
        }
        this.context = context;
        this.dataset = dataset;
        this.batchSize = batchSize;
        this.shuffle = shuffle;
        this.dropLast = dropLast;
        this.seed = seed;
        size = Math.toIntExact(dataset.size());
        batching = new SequenceBatching(dataset, size, tokenBudget, lengthBucketSize, dynamicPadding);
        order = ordering(0);
        plan = batching.plan(order, batchSize, dropLast);
    }

    public static Builder builder(ExecutionContext context, Dataset dataset) {
        return new Builder(context, dataset);
    }

    private int[] ordering(long epoch) {
        int[] result = new int[size];
        for (int i = 0; i < size; i++) {
            result[i] = i;
        }
        if (shuffle) {
            Random random = new Random(seed ^ Long.rotateLeft(epoch * 0x9e3779b97f4a7c15L, 17));
            for (int i = size - 1; i > 0; i--) {
                int j = random.nextInt(i + 1);
                int old = result[i];
                result[i] = result[j];
                result[j] = old;
            }
        }
        batching.sort(result);
        return result;
    }

    public boolean hasNext() {
        ensureOpen();
        return batchCursor < plan.ends().length;
    }

    public Batch next() {
        if (!hasNext()) {
            throw new NoSuchElementException("Epoch exhausted");
        }
        int end = plan.ends()[batchCursor];
        Batch result = batching.batch(context, dataset, Arrays.copyOfRange(order, cursor, end), plan.widths()[batchCursor]);
        cursor = end;
        batchCursor++;
        return result;
    }

    public void nextEpoch() {
        ensureOpen();
        long next = Math.addExact(epoch, 1);
        int[] nextOrder = ordering(next);
        var nextPlan = batching.plan(nextOrder, batchSize, dropLast);
        epoch = next;
        cursor = batchCursor = 0;
        order = nextOrder;
        plan = nextPlan;
    }

    public State state() {
        ensureOpen();
        return new State(seed, epoch, cursor, batchSize, shuffle, dropLast, size, batching.identity());
    }

    public void restore(State state) {
        var restored = restored(state);
        epoch = state.epoch;
        cursor = state.cursor;
        batchCursor = restored.batchCursor;
        order = restored.order;
        plan = restored.plan;
    }

    /**
     * Validate compatibility without changing the current ordering or cursor.
     */
    public void validateState(State state) {
        restored(state);
    }

    private Restored restored(State state) {
        ensureOpen();
        if (state.seed != seed || state.batchSize != batchSize || state.shuffle != shuffle || state.dropLast != dropLast || state.size != size
                || !state.batchingIdentity.equals(batching.identity()) || state.epoch < 0 || state.cursor < 0 || state.cursor > size) {
            throw new IllegalArgumentException("Loader state/configuration mismatch");
        }
        int[] restoredOrder = ordering(state.epoch);
        var restoredPlan = batching.plan(restoredOrder, batchSize, dropLast);
        int index = state.cursor == 0 ? 0 : Arrays.binarySearch(restoredPlan.ends(), state.cursor) + 1;
        if (state.cursor == size && batching.identity().isEmpty()) index = restoredPlan.ends().length;
        if (index < 0 || index == 0 && state.cursor != 0)
            throw new IllegalArgumentException("Loader cursor is not a batch boundary");
        return new Restored(restoredOrder, restoredPlan, index);
    }

    public int remainingBatches() {
        ensureOpen();
        return plan.ends().length - batchCursor;
    }

    public int batchesPerEpoch() {
        ensureOpen();
        return plan.ends().length;
    }

    public int consumedBatches() {
        ensureOpen();
        return batchCursor;
    }

    /**
     * Validate and count completed batches without changing the live loader.
     */
    public int consumedBatches(State state) {
        return restored(state).batchCursor;
    }

    public ExecutionContext context() {
        ensureOpen();
        return context;
    }

    public String datasetIdentity() {
        ensureOpen();
        String identity = Objects.requireNonNull(dataset.checkpointIdentity(), "Dataset checkpoint identity");
        return batching.identity().isEmpty() ? identity : "sequence-loader:v1:" + identity.length() + ":" + identity + ":" + batching.identity();
    }

    private void ensureOpen() {
        context.ensureOpen();
        if (closed) {
            throw new IllegalStateException("Loader is closed");
        }
    }

    @Override
    public void close() {
        closed = true;
    }

    private record Restored(int[] order, SequenceBatching.Plan plan, int batchCursor) {
    }

    /**
     * Borrows the context and dataset; each build starts an independent cursor.
     */
    public static final class Builder {
        private final ExecutionContext context;
        private final Dataset dataset;
        private int batchSize = 32;
        private boolean shuffle, dropLast;
        private long seed;
        private long tokenBudget;
        private int lengthBucketSize;
        private boolean dynamicPadding;

        private Builder(ExecutionContext context, Dataset dataset) {
            this.context = Objects.requireNonNull(context);
            this.dataset = Objects.requireNonNull(dataset);
        }

        public Builder batchSize(int value) {
            batchSize = value;
            return this;
        }

        public Builder shuffle(boolean value) {
            shuffle = value;
            return this;
        }

        public Builder dropLast(boolean value) {
            dropLast = value;
            return this;
        }

        public Builder seed(long value) {
            seed = value;
            return this;
        }

        /**
         * Maximum padded input positions (rows times maximum length), enabling dynamic padding.
         */
        public Builder tokenBudget(long value) {
            if (value < 1) throw new IllegalArgumentException("Positive token budget required");
            tokenBudget = value;
            return this;
        }

        /**
         * Stable length sort within seeded ordering windows; enables dynamic padding.
         */
        public Builder lengthBucketSize(int value) {
            if (value < 1) throw new IllegalArgumentException("Positive length bucket size required");
            lengthBucketSize = value;
            return this;
        }

        /**
         * Trim only padding; token budgets and length buckets always enable this behavior.
         */
        public Builder dynamicPadding(boolean value) {
            dynamicPadding = value;
            return this;
        }

        public DataLoader build() {
            return new DataLoader(context, dataset, batchSize, shuffle, dropLast, seed, tokenBudget, lengthBucketSize, dynamicPadding);
        }
    }

    public record State(long seed, long epoch, int cursor, int batchSize, boolean shuffle, boolean dropLast, int size,
                        String batchingIdentity) {
        public State {
            Objects.requireNonNull(batchingIdentity);
        }

        /**
         * Existing fixed-size source/binary construction and seven-key metadata remain supported.
         */
        public State(long seed, long epoch, int cursor, int batchSize, boolean shuffle, boolean dropLast, int size) {
            this(seed, epoch, cursor, batchSize, shuffle, dropLast, size, "");
        }

        public static State fromMetadata(Map<String, String> values) {
            for (String key : new String[]{"loader.shuffle", "loader.dropLast"}) {
                if (!"true".equals(values.get(key)) && !"false".equals(values.get(key))) {
                    throw new IllegalArgumentException("Invalid loader boolean " + key);
                }
            }
            String batching = values.getOrDefault("loader.batching", "");
            if (values.containsKey("loader.batching") && batching.isEmpty())
                throw new IllegalArgumentException("Empty loader batching identity");
            return new State(Long.parseLong(values.get("loader.seed")), Long.parseLong(values.get("loader.epoch")), Integer.parseInt(values.get("loader.cursor")),
                    Integer.parseInt(values.get("loader.batchSize")), Boolean.parseBoolean(values.get("loader.shuffle")), Boolean.parseBoolean(values.get("loader.dropLast")), Integer.parseInt(values.get("loader.size")), batching);
        }

        public State atStart() {
            return new State(seed, epoch, 0, batchSize, shuffle, dropLast, size, batchingIdentity);
        }

        public Map<String, String> metadata() {
            var values = new LinkedHashMap<>(Map.of("loader.seed", Long.toString(seed), "loader.epoch", Long.toString(epoch), "loader.cursor", Integer.toString(cursor),
                    "loader.batchSize", Integer.toString(batchSize), "loader.shuffle", Boolean.toString(shuffle), "loader.dropLast", Boolean.toString(dropLast), "loader.size", Integer.toString(size)));
            if (!batchingIdentity.isEmpty()) values.put("loader.batching", batchingIdentity);
            return Map.copyOf(values);
        }
    }
}

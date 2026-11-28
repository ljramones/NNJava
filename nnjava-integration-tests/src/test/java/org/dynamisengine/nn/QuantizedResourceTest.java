package org.dynamisengine.nn;

import org.dynamisengine.nn.backend.*;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.junit.jupiter.api.Test;

import java.lang.foreign.MemorySegment;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Provider-neutral ownership checks: no numerical reference or GPU driver required.
 */
class QuantizedResourceTest {
    private static final QuantizedWeightState.Spec SPEC = new QuantizedWeightState.Spec(QuantizedWeightState.Format.Q4_0, 2, 32);

    private static Backend backend(AtomicInteger closed, AtomicBoolean inFlight) {
        Backend cpu = BackendProviders.open("vectrix", "cpu");
        return (Backend) Proxy.newProxyInstance(Backend.class.getClassLoader(), new Class<?>[]{Backend.class}, (proxy, method, args) -> {
            if (method.getName().equals("supportsQuantizedWeights")) {
                return true;
            }
            if (method.getName().equals("importQuantizedWeights")) {
                return new QuantizedWeightState() {
                    public Completion project(KernelTensor input, KernelTensor output) {
                        inFlight.set(true);
                        return new Completion() {
                            public boolean isDone() {
                                return false;
                            }

                            public void await() {
                                inFlight.set(false);
                            }
                        };
                    }

                    public Completion gather(KernelTensor indices, KernelTensor output) {
                        return project(indices, output);
                    }

                    public long residentBytes() {
                        return 36;
                    }

                    public void close() {
                        assertFalse(inFlight.get(), "drain work before freeing weight storage");
                        closed.incrementAndGet();
                    }
                };
            }
            try {
                return method.invoke(cpu, args);
            } catch (InvocationTargetException error) {
                throw error.getCause();
            }
        });
    }

    @Test
    void lastWeightHandleDrainsAcceptedWorkAndClosesOneSharedAllocation() {
        var closed = new AtomicInteger();
        var inFlight = new AtomicBoolean();
        try (var context = ExecutionContext.create(backend(closed, inFlight));
             var input = context.tensor(new float[32], Shape.of(1, 32))) {
            var first = context.quantizedWeights(SPEC, MemorySegment.ofArray(new byte[36]));
            var retained = first.retain();
            first.close();
            assertEquals(0, closed.get());
            try (var output = retained.project(input)) {
                assertTrue(inFlight.get());
                retained.close();
                assertFalse(inFlight.get());
                assertEquals(1, closed.get());
                retained.close();
                assertEquals(1, closed.get());
            }
            assertThrows(IllegalStateException.class, retained::retain);
        }
        assertEquals(1, closed.get());
    }

    @Test
    void contextClosesForgottenWeightsAndRejectsBadImportBeforeCallingProvider() {
        var closed = new AtomicInteger();
        var inFlight = new AtomicBoolean();
        var context = ExecutionContext.create(backend(closed, inFlight));
        assertThrows(IllegalArgumentException.class, () -> context.quantizedWeights(SPEC, MemorySegment.ofArray(new byte[35])));
        try (var tape = context.gradientTape()) {
            assertThrows(IllegalStateException.class, () -> context.quantizedWeights(SPEC, MemorySegment.ofArray(new byte[36])));
        }
        var forgotten = context.quantizedWeights(SPEC, MemorySegment.ofArray(new byte[36]));
        var retained = forgotten.retain();
        context.close();
        assertEquals(1, closed.get());
        forgotten.close();
        retained.close();
        context.close();
        assertEquals(1, closed.get());
        assertThrows(IllegalArgumentException.class, () -> new QuantizedWeightState.Spec(QuantizedWeightState.Format.Q4_0, 2, 31));
    }

    @Test
    void moduleCleanupContinuesAfterAChildCloseFailure() {
        try (var context = ExecutionContext.cpu()) {
            var ownerContext = context;
            var closed = new AtomicInteger();
            class Child extends org.dynamisengine.nn.nn.AbstractModule {
                private final boolean fail;

                Child(boolean fail) {
                    super(ownerContext);
                    this.fail = fail;
                }

                @Override
                public void close() {
                    super.close();
                    closed.incrementAndGet();
                    if (fail) {
                        throw new IllegalStateException("injected child close failure");
                    }
                }
            }
            class Parent extends org.dynamisengine.nn.nn.AbstractModule {
                Parent() {
                    super(ownerContext);
                    register("first", new Child(true));
                    register("second", new Child(false));
                    try (var value = context.tensor(new float[]{1}, Shape.of(1), true)) {
                        register("own", value);
                    }
                }
            }
            var parent = new Parent();
            assertThrows(IllegalStateException.class, parent::close);
            assertEquals(2, closed.get());
            assertEquals(0, context.liveAllocations());
            parent.close();
            assertEquals(2, closed.get());
        }
    }
}

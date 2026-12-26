import java.io.*;
import java.nio.file.*;
import java.util.Random;

/** Trainable B(Ah) term on top of the frozen full-vocabulary projection. */
final class Adapter {
    final int width, vocab, rank;
    final float[] a, b, ga, gb, ma, mb, va, vb;
    final float scale;
    int updates;
    private static final int MAGIC = 0x53323741;

    Adapter(int width, int vocab, int rank, long seed) {
        this.width = width;
        this.vocab = vocab;
        this.rank = rank;
        scale = (float)(1 / Math.sqrt(width));
        a = new float[rank * width];
        b = new float[vocab * rank];
        ga = new float[a.length]; gb = new float[b.length];
        ma = new float[a.length]; mb = new float[b.length];
        va = new float[a.length]; vb = new float[b.length];
        Random random = new Random(seed);
        for (int i = 0; i < a.length; i++) a[i] = (float)random.nextGaussian();
    }

    float[] apply(float[] logits, float[] hidden) {
        if (hidden.length != width || logits.length != vocab) throw new IllegalArgumentException("Dimension mismatch");
        float[] z = new float[rank];
        for (int j = 0; j < rank; j++) {
            float s = 0;
            for (int d = 0; d < width; d++) s += a[j*width+d] * hidden[d];
            z[j] = s * scale;
        }
        for (int v = 0; v < vocab; v++) {
            float s = 0;
            for (int j = 0; j < rank; j++) s += b[v*rank+j] * z[j];
            logits[v] += s;
        }
        return z;
    }

    void accumulate(float[] h, float[] z, double[] student, double[] teacher) {
        double[] dz = new double[rank];
        for (int v = 0; v < vocab; v++) {
            float g = (float)(student[v] - teacher[v]);
            for (int j = 0; j < rank; j++) {
                int k = v*rank+j;
                gb[k] += g*z[j];
                dz[j] += g*b[k];
            }
        }
        for (int j = 0; j < rank; j++) {
            float g = (float)(dz[j]*scale);
            for (int d = 0; d < width; d++) ga[j*width+d] += g*h[d];
        }
    }

    void finish(int positions, double lr) {
        if (positions<=0 || !(lr>0 && lr<=1)) throw new IllegalArgumentException();
        updates++;
        double correction1 = 1-Math.pow(0.9,updates);
        double correction2 = 1-Math.pow(0.999,updates);
        update(a, ga, ma, va, positions, lr, correction1, correction2);
        update(b, gb, mb, vb, positions, lr, correction1, correction2);
    }

    private static void update(float[] w, float[] g, float[] m, float[] v, int n, double lr, double c1, double c2) {
        for (int i=0;i<w.length;i++) {
            float grad = g[i]/n;
            m[i] = 0.9f*m[i] + 0.1f*grad;
            v[i] = 0.999f*v[i] + 0.001f*grad*grad;
            w[i] -= (float)(lr*(m[i]/c1)/(Math.sqrt(v[i]/c2)+1e-8));
            if (!Float.isFinite(w[i])) throw new ArithmeticException("nonfinite adapter parameter");
            g[i]=0;
        }
    }

    void save(Path path) throws IOException {
        try (var f=new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(path,StandardOpenOption.CREATE_NEW)))) {
            f.writeInt(MAGIC); f.writeInt(width); f.writeInt(vocab); f.writeInt(rank); f.writeInt(updates);
            for (float x:a) f.writeFloat(x);
            for (float x:b) f.writeFloat(x);
        }
    }

    static Adapter load(Path path) throws IOException {
        try (var f=new DataInputStream(new BufferedInputStream(Files.newInputStream(path)))) {
            if (f.readInt()!=MAGIC) throw new IOException("Wrong adapter format");
            int d=f.readInt(), n=f.readInt(), r=f.readInt(), u=f.readInt();
            if(d<=0 || d>4096 || n<=0 || n>128256 || r<=0 || r>64 || u<0 || Files.size(path)!=20+4L*(d+n)*r) throw new IOException("Invalid adapter dimensions");
            Adapter z=new Adapter(d,n,r,0L);
            z.updates=u;
            for(int i=0;i<z.a.length;i++)z.a[i]=f.readFloat();
            for(int i=0;i<z.b.length;i++)z.b[i]=f.readFloat();
            if (f.read()!=-1) throw new IOException("Extra adapter data");
            return z;
        }
    }
}

import java.util.Arrays;

/** Independent central difference of the actual adapter using a recomputed forward KL. */
public final class GradientAudit {
    static final float[] H = {.21f, -.85f, 1.2f, .5f, -.42f};
    static final float[] LOGITS = {.4f,-1.2f,.2f,1.7f};
    static final float[] TARGET = {-.3f,.2f,.8f,-.6f};
    static double[] probabilities(float[] scores) {
        double max=Double.NEGATIVE_INFINITY;
        for(float s:scores) max=Math.max(max,s);
        double[] p=new double[scores.length]; double sum=0;
        for(int i=0;i<scores.length;i++){p[i]=Math.exp(scores[i]-max);sum+=p[i];}
        for(int i=0;i<p.length;i++)p[i]/=sum;
        return p;
    }
    static double loss(Adapter a) {
        float[] s=LOGITS.clone();a.apply(s,H);
        double[] p=probabilities(s), q=probabilities(TARGET);double v=0;
        for(int j=0;j<q.length;j++)v+=q[j]*Math.log(q[j]/p[j]);
        return v;
    }
    static double check(Adapter a,float[] w,float[] gradient) {
        double worst=0;
        for(int i=0;i<w.length;i++) {
            float orig=w[i];
            float lo=orig-.004f,hi=orig+.004f;w[i]=hi;double plus=loss(a);
            w[i]=lo;double minus=loss(a);w[i]=orig;
            double finite=(plus-minus)/(hi-lo);double err=Math.abs(finite-gradient[i]);
            if(err>1e-4) throw new AssertionError("gradient "+i+" diff "+err);
            worst=Math.max(worst,err);
        }
        return worst;
    }
    public static void main(String[] args) {
        Adapter a=new Adapter(H.length,LOGITS.length,3,2711);
        for(int i=0;i<a.b.length;i++)a.b[i]=(i%4-1.5f)*.45f;
        float[] s=LOGITS.clone();float[] z=a.apply(s,H);
        a.accumulate(H,z,probabilities(s),probabilities(TARGET));
        double aErr=check(a,a.a,a.ga),bErr=check(a,a.b,a.gb);
        System.out.printf("{\"parameters_checked\":%d,\"worst_A_absolute_gradient_error\":%.12g,\"worst_B_absolute_gradient_error\":%.12g,\"tolerance\":0.0001}%n",a.a.length+a.b.length,aErr,bErr);
    }
}

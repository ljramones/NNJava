import java.util.Arrays;

/** Independent check of each analytic parameter derivative using central finite differences. */
public final class AdapterGradientTest {
    private static double loss(Adapter m,float[] h,float[] base,float[] teacher) {
        float[] current=base.clone();
        m.apply(current,h);
        return Step27.Loss.from(Step27.Dist.of(current),Step27.Dist.of(teacher),current,teacher).kl();
    }
    public static void main(String[] args) {
        float[] h={-1.2f,.8f,1.6f,-.1f,1.7f};
        float[] s={1.1f,.3f,-.05f,-2.5f,1.2f};
        float[] t={.32f,2.5f,-.8f,.9f,.2f};
        Adapter m=new Adapter(5,5,3,17);
        for(int i=0;i<m.b.length;i++)m.b[i]=(float)(Math.sin(i*.55)*.5);
        float[] logits=s.clone();float[] z=m.apply(logits,h);
        m.accumulate(h,z,Step27.Dist.of(logits).p(),Step27.Dist.of(t).p());
        float[][] trainable={m.a,m.b},grads={m.ga,m.gb};
        int checked=0;
        double max=0;
        for(int group=0;group<2;group++){
            for(int i=0;i<trainable[group].length;i++){
                float[] p=trainable[group];
                float orig=p[i];float hi=orig+.002f,lo=orig-.002f;
                p[i]=hi;double plus=loss(m,h,s,t);
                p[i]=lo;double minus=loss(m,h,s,t);
                p[i]=orig;
                double diff=(plus-minus)/(hi-lo);
                double err=Math.abs(diff-grads[group][i]);
                if(err>5e-5)throw new AssertionError("mismatch at "+i+" err="+err);
                max=Math.max(err,max);checked++;
            }
        }
        System.out.println("{\"derivatives_checked\":"+checked+",\"max_absolute_error\":"+max+",\"perturbation\":0.002}");
    }
}

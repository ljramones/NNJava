import java.util.Random;

/** Independent finite-difference check of the exact two-reference objective used for each student. */
class Check34 {
    static double exact(float[] x,float[] s,float[] t){
        var px=Step28.Dist.of(x);var source=Step28.Dist.of(s);var teacher=Step28.Dist.of(t);double value=0;
        for(int i=0;i<x.length;i++){
            value+=.5*source.p()[i]*(s[i]-source.logZ()-x[i]+px.logZ());
            value+=.5*teacher.p()[i]*(t[i]-teacher.logZ()-x[i]+px.logZ());
        }
        return value;
    }
    public static void main(String[] args){
        Random rng=new Random(34001);int checked=0;double worst=0,scalarError=0;
        for(boolean paired:new boolean[]{false,true}){
            float[] source=new float[17],own=new float[17],sibling=new float[17],x=new float[17],t=new float[17];
            for(int i=0;i<x.length;i++){
                source[i]=(float)rng.nextGaussian();own[i]=(float)rng.nextGaussian();sibling[i]=(float)rng.nextGaussian();x[i]=(float)rng.nextGaussian();
                t[i]=paired?(float)(3.0*own[i]-2.0*sibling[i]):own[i];
            }
            var sd=Step28.Dist.of(source);var soft=Distill34.soft(source,sd,t);var xd=Step28.Dist.of(x);
            double scalar=xd.logZ()+soft.entropyTerm();
            for(int i=0;i<x.length;i++)scalar-=soft.mean()[i]*x[i];
            scalarError=Math.max(scalarError,Math.abs(scalar-exact(x,source,t)));
            for(int i=0;i<x.length;i++){
                float before=x[i];x[i]=before+.001f;float hi=x[i];double plus=exact(x,source,t);
                x[i]=before-.001f;float lo=x[i];double minus=exact(x,source,t);x[i]=before;
                double derivative=(plus-minus)/(hi-lo);
                worst=Math.max(worst,Math.abs(derivative-(xd.p()[i]-soft.mean()[i])));checked++;
            }
        }
        if(worst>2e-7||scalarError>1e-9)throw new AssertionError(worst+" "+scalarError);
        System.out.printf(java.util.Locale.ROOT,"{\"coordinates\":%d,\"max_abs_gradient_error\":%.12g,\"max_abs_objective_error\":%.12g}%n",checked,worst,scalarError);
    }
}

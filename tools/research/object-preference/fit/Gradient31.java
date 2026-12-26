import java.util.*;

/** Central differences for the complete objective, including shared-root and foil-only states. */
public final class Gradient31 {
    static Group29.State state(int i){
        float[] h=new float[4],base=new float[6],teacher=new float[6];
        for(int k=0;k<4;k++)h[k]=(float)Math.cos((i+1)*(k+1)*.31);
        for(int k=0;k<6;k++){
            base[k]=(float)Math.sin(i*.64+k*.53);
            teacher[k]=(float)Math.cos(k*.29-i*.73);
        }
        return new Group29.State(i,h,base,teacher,Step28.Dist.of(teacher));
    }
    static Fit31.Paths path(int s) {
        int n=s*10;
        return new Fit31.Paths(List.of(state(n),state(n+1),state(n+2)),
              List.of(new Fit31.Node(state(n+3),1,3),new Fit31.Node(state(n+4),4,-1),
                      new Fit31.Node(state(n+5),-1,2),new Fit31.Node(state(n+6),-1,4)),
              1,3,"test",List.of(0),List.of(1,4),List.of(3,2,4));
    }
    static double loss(Adapter a,Fit31.Paths[] p,boolean pref,boolean bw){
        List<Fit31.Metrics> m=new ArrayList<>();
        for(int s=0;s<2;s++)m.add(Fit31.evaluate(a,p[s],s,Fit31.support(p[s],s,0,0),pref,bw,new double[a.vocab]));
        return Fit31.objective(m,pref);
    }
    public static void main(String[] args){
        var paths=new Fit31.Paths[]{path(0),path(1)};double max=0;int checked=0;
        for(boolean pref:new boolean[]{false,true}){
            var a=new Adapter(4,6,3,37);
            for(int i=0;i<a.b.length;i++)a.b[i]=(float)(.22*Math.sin(.73*i));
            loss(a,paths,pref,true);
            for(int j=0;j<2;j++){
                float[] p=j==0?a.a:a.b,g=j==0?a.ga:a.gb;
                for(int i=0;i<p.length;i++){
                    float orig=p[i],hi=orig+.003f,lo=orig-.003f;
                    p[i]=hi;double plus=loss(a,paths,pref,false);
                    p[i]=lo;double minus=loss(a,paths,pref,false);p[i]=orig;
                    double err=Math.abs(g[i]-(plus-minus)/(hi-lo));
                    if(!(err<8e-5))throw new AssertionError("Derivative error "+err);
                    max=Math.max(max,err);checked++;
                }
            }
        }
        if(Fit31.sigmoidNeg(-1000)!=1||Fit31.sigmoidNeg(1000)!=0||Fit31.softplus(1000)!=1000)throw new AssertionError();
        System.out.println("{\"derivatives_checked\":"+checked+",\"max_abs\":"+max+",\"tolerance\":0.00008,\"epsilon\":0.003,\"arms\":[\"kl\",\"preference\"],\"distinct_lengths\":[2,3],\"shared_root\":true}");
    }
}

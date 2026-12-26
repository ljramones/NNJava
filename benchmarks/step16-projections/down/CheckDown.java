package org.dynamisengine.nn.inference.llama31metal;
import java.nio.*;
import java.nio.file.*;
import org.dynamisengine.gpu.primitives.GgufBlocks;

/** CPU validation of logical row addressing, signed scales, and the explicit reduction order. */
public final class CheckDown {
    static final int K=14336;
    static ByteBuffer read(Path path) throws Exception {
        return ByteBuffer.wrap(Files.readAllBytes(path)).order(ByteOrder.LITTLE_ENDIAN);
    }
    static float half(int w) {return Float.float16ToFloat((short)w);}
    static short dot(ByteBuffer p, boolean q6, ByteBuffer activation, float residual) {
        int highAt=K/2, paramsAt=K/2+(q6?K/4:0);
        float[] laneAcc=new float[32];
        for (int unit=0;unit<K/32;unit++) {
            int at=paramsAt+(unit/8)*(q6?20:16), pair=unit&7;
            float first=0f, second=0f, sum=0f;
            for(int i=0;i<32;i++) {
                int code=(p.getInt(16*unit+4*(i/8))>>>(4*(i&7)))&15;
                if(q6)code=(code|(((p.getInt(highAt+8*unit+4*(i/16))>>>(2*(i&15)))&3)<<4))-32;
                float av=half(activation.getShort(2*(unit*32+i)));
                if(q6 && i>=16)second=Math.fma(av,code,second);else first=Math.fma(av,code,first);
                if(!q6)sum+=av;
            }
            float d=half(p.getShort(at));
            if(q6) {
                float d0=d*p.get(at+4+pair*2),d1=d*p.get(at+5+pair*2);
                laneAcc[unit&31]=(laneAcc[unit&31]+d0*first)+d1*second;
            } else {
                int x=pair&3;
                int s=p.get(at+4+x)&255,m=p.get(at+8+x)&255,c=p.get(at+12+x)&255;
                int sc=pair<4?s&63:(c&15)|((s>>>6)<<4);
                int mn=pair<4?m&63:(c>>>4)|((m>>>6)<<4);
                laneAcc[unit&31]+=(d*sc)*first-(half(p.getShort(at+2))*mn)*sum;
            }
        }
        for(int w=16;w>0;w/=2)for(int j=0;j<w;j++)laneAcc[j]+=laneAcc[j+w];
        return Float.floatToFloat16(laneAcc[0]+residual);
    }
    public static void main(String[] args) throws Exception {
        int q4=0,q6=0;
        try(var checkpoint=Gguf.open(Path.of(args[0]))) {
            for (int layer=0;layer<32;layer++) {
                var tensor=checkpoint.tensor("blk."+layer+".ffn_down.weight");
                boolean six=GgufBlocks.Type.of(tensor.typeId())==GgufBlocks.Type.Q6_K;
                String p=String.format("L%02d.",layer);
                Path base=Path.of(args[1]);
                var a=read(base.resolve(p+"gate.f16"));var r=read(base.resolve(p+"residual2.f16"));var y=read(base.resolve(p+"down_out.f16"));
                for(int row:new int[]{0,1,(layer*101+35)%4096,4095}) {
                    var packed=checkpoint.rows(tensor,row,1);
                    short v=dot(ByteBuffer.wrap(packed.bytes()).order(ByteOrder.LITTLE_ENDIAN),six,a,half(r.getShort(2*row)));
                    if(v!=y.getShort(2*row))throw new AssertionError(p+row+" expected "+y.getShort(row*2)+" got "+v);
                    if(six)q6++;else q4++;
                }
            }
        }
        if(q4!=64 || q6!=64)throw new AssertionError();
        System.out.println("CPU down reference matches Step 15 captured FP16 output on 64 Q4_K and 64 Q6_K rows across 32 layers.");
    }
}

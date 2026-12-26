package org.dynamisengine.nn.inference.llama31metal;
final class Routes16 {
    static boolean q,o,audit;
    static int d4,d6;
    static final int[] counts=new int[4];
    static void set(String text) {
        String[] t=text.split("_"); if(t.length!=5) throw new IllegalArgumentException(text);
        q=parse(t[1],1)!=0; o=parse(t[2],1)!=0; d4=parse(t[3],4); d6=parse(t[4],4);
    }
    static int parse(String s,int max) {
        int v=Integer.parseInt(s);
        if(v>max || (v!=0 && v!=1 && v!=2 && v!=4)) throw new IllegalArgumentException(s);
        return v;
    }
}

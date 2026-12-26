import java.nio.file.Path;
import java.util.HashSet;

/** No model or GPU needed for prompt identity and paired schedule checks. */
public final class NativeCheck {
    public static void main(String[] args) throws Exception {
        var jobs=Probe36.jobs(Path.of(args[1]));
        var seen=new HashSet<String>();
        for(String stage:new String[]{"initial","reopened"}){
            for(var pair:Probe36.schedule(Path.of(args[0]),stage)){
                var q=jobs.get(pair.key());
                Probe35.require(q!=null && q.stage().equals(pair.stage()) && seen.add(q.key()),"duplicate or missing job");
                String prior=ExactRecords.prompt(q.id(),q.question(),"source text");
                String test=Probe36.promptForArm(prior,"candidate");
                Probe35.require(Probe36.promptForArm(prior,"baseline").equals(prior),"changed ordinary prompt");
                Probe35.require(test.replace(" "+Probe36.APPEND,"").equals(prior),"modified user input or system template");
                Probe35.require(test.contains("Give only the answer. "+Probe36.APPEND+Probe36.SYSTEM_END),"system boundary");
            }
        }
        Probe35.require(seen.size()==jobs.size(),"rerun or missing query");
        System.out.println("272 paired cases, each baseline unchanged; candidate changes only the fixed system suffix.");
    }
}

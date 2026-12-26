from pathlib import Path
import json
base=Path(__file__).resolve().parent
phrases={
 'e_base_good':'Both answers remained correct after swapping the facts.',
 'e_base_bad':'At least one generated answer failed after swapping the facts.',
 'e_quant_damage':'Original precision recovered an answer pair lost in the low precision target.',
 'e_intrinsic':'The original precision model also failed to answer both versions correctly.',
 'e_tie':'The target was uncertain about which of the plausible answers was correct.',
 'e_confident':'The target strongly preferred the correct answer over the distractors.',
 'e_feedback_win':'The latest trial recovered answers on the observed cases.',
 'e_feedback_loss':'The latest trial performed no better on the observed cases.',
 'e_restore':'Loss of weight precision contributed to an incorrect answer.',
 'e_orders':'More than one repair can contribute to the same outcome.',
 'kind_repair':'Choose a repair for this target given its observed successes and failures.',
 'kind_rule':'Choose a learning rule for a fresh repair policy given its observed successes and failures.',
 'q4_d2':'Run the low precision target for two refinement passes.',
 'q4_d4':'Run the low precision target for four refinement passes.',
 'q4_d8':'Run the low precision target for eight refinement passes.',
 'r4_d2':'Restore the eligible original weight group and run two refinement passes.',
 'r4_d4':'Restore the eligible original weight group and run four refinement passes.',
 'r4_d8':'Restore the eligible original weight group and run eight refinement passes.',
 'r0':'Train with the final score assigned to every action and uniform episode weights.',
 'r1':'Measure action credit by replaying each two-action trajectory with that action omitted.',
 'r2':'Give the represented failure categories equal weight in each training batch.',
 'r3':'Apply action omission credit and give the represented failure categories equal training weight.',
}
(base/'embedding-input.json').write_text(json.dumps([{'id':k,'text':s} for k,s in phrases.items()],indent=2)+'\n')

from blind import card,redact,strict
from grade import selftest
selftest()
v=[['Mira'.lower(),'nora'],['prism','filter']]
a='Nora takes the filter. Mira takes the prism.'
assert strict(a,v)==dict(asserted_fields=[None,None],mentions=[['mira','nora'],['filter','prism']])
assert strict('Mira takes prism, not filter.',v)==dict(asserted_fields=['mira','prism'],mentions=[['mira'],['filter','prism']])
assert card(a,v)==card(a,[r[::-1] for r in v])
assert redact('Record k001 is K001.',{'K001','K002'})=='Record <ID> is <ID>.'
assert redact('Mira takes filter',{'K001'})!='Mira takes prism'
print('Inherited strict extraction, blind key, raw mentions and ID masking passed.')

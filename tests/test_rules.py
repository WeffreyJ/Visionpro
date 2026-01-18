from vision.rules.engine import eval_rules
from vision.models import Zone
def test_eval_rules_if_payload():
    zones=[Zone(name="A", points=[(0,0),(1,0),(1,1),(0,1)])]
    tracks=[{"id":1,"bbox":(10,10,20,20),"cls":"person","conf":0.9}]
    rules=[{"name":"x","if":{"zone":"A","cls":"person","count_gt":0},"then":["alert"]}]
    out=eval_rules(tracks, zones, rules, (100,100))
    assert out and out[0]["if"]["zone"]=="A"

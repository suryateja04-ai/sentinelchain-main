"""Phase-IV portal update: an "Optimisation" page in the ML workspace with the failure analysis,
every Phase-IV experiment, the one-shot confirmation on dev_confirm and the final hospital-wise
performance. Runs on the bundle after tools/phase3_portal_patch.py.

    python tools/phase4_portal_data.py     # results -> tools/portal_data/phase4.json
    python tools/phase4_portal_patch.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JS = os.path.join(ROOT, "assets", "index-3468f964.js")
CSS = os.path.join(ROOT, "assets", "index-eb46f456.css")
MARK = "P4Page__"

s = open(JS, encoding="utf-8").read()
if "P3Page__" not in s:
    sys.exit("run tools/phase3_portal_patch.py first")
if MARK in s:
    sys.exit("bundle already has the Phase-IV page")
d = json.load(open(os.path.join(ROOT, "tools", "portal_data", "phase4.json"), encoding="utf-8"))
J = lambda o: json.dumps(o, ensure_ascii=False, separators=(",", ":"))


def sub(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        sys.exit(f"expected {count} match(es), found {n}: {old[:90]!r}")
    s = s.replace(old, new)


PAGE = r'''
const P4__=__P4JSON__;
function P4Page__(){const D=P4__,[tab,setTab]=E.useState("objectives"),[sys,setSys]=E.useState("phase4_proposed:dev_confirm"),
pct=(v,n=1)=>v==null?"—":`${(v*100).toFixed(n)}%`,pts=v=>`${v>=0?"+":"−"}${Math.abs(v*100).toFixed(1)}`,ci=c=>`${(c[0]*100).toFixed(1)}–${(c[1]*100).toFixed(1)}`,
C=D.confirm,dl=C.delta,F=D.final[sys],P=D.final["phase4_proposed:dev_confirm"].both,R=D.final["phase4_reference:dev_confirm"].both,
TABS=[["objectives","Objectives & horizons"],["ensemble","Ensemble weighting"],["alerts","Alert rules"],["seeds","Patient-balanced · 3 seeds"]],
SYS=[["phase4_proposed:dev_confirm","Phase IV proposed · dev_confirm"],["phase4_reference:dev_confirm","Phase IV reference · dev_confirm"],["phase3_locked:lock","Phase III · lockbox"],["phase3_locked:test","Phase III · test"]],
HL={A:"Hospital A",B:"Hospital B",both:"Both hospitals"},
cmp=[["Sepsis patients flagged before onset",R.det,P.det,dl.det_fa15,1],["Flagged ≥ 6 h before onset",R.det6,P.det6,dl.det6_fa15,1],["Alert in the 12 h before onset",R.w12,P.w12,dl.det12w_fa15,1],
["Non-sepsis patients with a false alert",R.fa,P.fa,dl.fa_rate,1],["PhysioNet normalised utility",R.utility,P.utility,dl.utility_fa15,0]],
crit=[["Utility gain, 95% CI above 0",C.criteria.utility_ci_above_zero],["Detection not worse than −3 points",C.criteria.det_noninferior],["False alerts up by at most 2 points",C.criteria.false_alert_increase_within_limit]];
return u.jsxs("div",{className:"page page--lab",children:[
u.jsx(zt,{variant:"lab",eyebrow:"phase iv · optimisation",title:"Optimisation",subtitle:"Why sepsis patients are missed, 27 improvement experiments on development patients, and the one change that held up – confirmed once on a sealed cohort that no evaluation had touched.",
meta:u.jsxs(u.Fragment,{children:[u.jsx("span",{className:"mono",children:"proposed: Phase-III ensemble with LightGBM trained on patient-balanced weights"}),u.jsxs("span",{className:"mono",children:["version ",D.version]})]})}),
u.jsxs("div",{className:"lab-metrics",children:[
u.jsx(Hi,{icon:bL,label:"flagged_before_onset",value:pct(P.det),note:`dev_confirm · reference ${pct(R.det)} · Δ ${pts(dl.det_fa15.mean)} (not significant)`,accent:!0}),
u.jsx(Hi,{icon:dO,label:"alert_in_12h_before_onset",value:pct(P.w12),note:`reference ${pct(R.w12)} · Δ ${pts(dl.det12w_fa15.mean)} [${pts(dl.det12w_fa15.ci[0])}, ${pts(dl.det12w_fa15.ci[1])}]`}),
u.jsx(Hi,{icon:Nh,label:"clinical_utility",value:P.utility.toFixed(3),note:`reference ${R.utility.toFixed(3)} · Δ +${dl.utility_fa15.mean.toFixed(3)} [${dl.utility_fa15.ci[0].toFixed(3)}, ${dl.utility_fa15.ci[1].toFixed(3)}]`}),
u.jsx(Hi,{icon:ML,label:"false_alert_rate",value:pct(P.fa),note:`non-sepsis patients · target ≤ 15% · reference ${pct(R.fa)}`}),
u.jsx(Hi,{icon:hA,label:"experiments",value:"27",note:"objectives, horizons, ensemble weighting, alert rules – on validation patients"}),
u.jsx(Hi,{icon:Ek,label:"changes_adopted",value:"1",note:"patient-balanced LightGBM · confirmed once on dev_confirm"}),
u.jsx(Hi,{icon:Rk,label:"sealed_cohort",value:`${(P.sepsis+P.non_sepsis).toLocaleString()}`,note:`dev_confirm patients (${P.sepsis} sepsis) · scored once, rule fixed beforehand`}),
u.jsx(Hi,{icon:EL,label:"latency",value:`${D.latency.total.toFixed(0)} ms`,note:`one patient-hour, one CPU thread · bundle ${D.latency.bundle_mb} MB`})]}),
u.jsxs("div",{className:"grid grid--lab-top",children:[
u.jsxs(pe,{title:"Why sepsis patients are missed",eyebrow:`validation · ${D.failure.missed} of ${D.failure.sepsis} sepsis patients missed · flagged before onset by onset time`,children:[u.jsx(Dt,{width:"100%",height:250,children:u.jsxs(ia,{data:D.failure.onset,layout:"vertical",margin:{top:4,right:56,left:8,bottom:0},children:[
u.jsx(Ot,{...Lt,horizontal:!1}),u.jsx(it,{type:"number",domain:[0,1],tickFormatter:x=>`${Math.round(x*100)}%`,...Me}),u.jsx(Je,{type:"category",dataKey:"band",width:150,...Me}),
u.jsx(Xe,{cursor:{fill:"rgba(255,255,255,0.03)"},content:u.jsx(Xt,{formatter:x=>pct(x)})}),
u.jsx(tn,{dataKey:"rate",name:"Flagged before onset",fill:"#4e9bf0",fillOpacity:.85,radius:[0,3,3,0],animationDuration:700,children:u.jsx(Hn,{dataKey:"rate",position:"right",formatter:x=>`${Math.round(x*100)}%`,className:"bar-label"})})]})}),
u.jsx("p",{className:"legend-note",children:"Sepsis that starts in the first 24 ICU hours, when little data exists, is caught 30–38% of the time; after 48 hours, 90%."})]}),
u.jsxs(pe,{title:"Root causes, ranked",eyebrow:"failure analysis on development patients",children:[u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[
u.jsx("thead",{children:u.jsxs("tr",{children:[u.jsx("th",{scope:"col",children:"#"}),u.jsx("th",{scope:"col",children:"Cause"}),u.jsx("th",{scope:"col",children:"Evidence"})]})}),
u.jsx("tbody",{children:D.failure.causes.map(c=>u.jsxs("tr",{children:[u.jsx("td",{className:"mono",children:c.rank}),u.jsx("td",{children:c.cause}),u.jsx("td",{className:"dim",children:c.evidence})]},c.rank))})]})}),
u.jsx("p",{className:"legend-note",children:"Age, sex and missing vital signs were not associated with misses."})]})]}),
u.jsxs(pe,{title:"Experiments on validation patients",eyebrow:"Δ sepsis patients flagged before onset at ≤ 15% false alerts, vs the same recipe without the change · paired patient bootstrap",actions:u.jsx("div",{className:"segmented segmented--lab fed-seg",role:"tablist","aria-label":"Experiment group",children:TABS.map(([k,l])=>u.jsx("button",{type:"button",role:"tab","aria-selected":tab===k,className:tab===k?"is-active":"",onClick:()=>setTab(k),children:l},k))}),children:[
tab==="seeds"?u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[u.jsx("thead",{children:u.jsxs("tr",{children:[u.jsx("th",{scope:"col",children:"Seed"}),u.jsx("th",{scope:"col",className:"is-right",children:"Δ detection (points)"}),u.jsx("th",{scope:"col",className:"is-right",children:"Δ utility [95% CI]"})]})}),
u.jsx("tbody",{children:D.seeds.map(r=>u.jsxs("tr",{children:[u.jsx("td",{className:"mono",children:r.seed}),u.jsx("td",{className:"is-right num mono",children:pts(r.d_det)}),u.jsx("td",{className:"is-right num mono",children:`+${r.d_util.toFixed(3)} [${r.d_util_ci[0].toFixed(3)}, ${r.d_util_ci[1].toFixed(3)}]`})]},r.seed))})]})}):
u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[u.jsx("thead",{children:u.jsxs("tr",{children:[u.jsx("th",{scope:"col",children:"Candidate"}),u.jsx("th",{scope:"col",className:"is-right",children:"Flagged before onset"}),u.jsx("th",{scope:"col",className:"is-right",children:"Δ points [95% CI]"}),u.jsx("th",{scope:"col",children:"Kept"})]})}),
u.jsx("tbody",{children:D.experiments[tab].map(r=>u.jsxs("tr",{children:[u.jsx("td",{children:r.name}),u.jsx("td",{className:"is-right num mono",children:pct(r.det)}),
u.jsxs("td",{className:`is-right num mono ${r.hi<0?"tone-amber":""}`,children:[pts(r.delta),u.jsx("span",{className:"p3-ci",children:`${pts(r.lo)}, ${pts(r.hi)}`})]}),
u.jsx("td",{children:u.jsx(Ke,{tone:r.name.startsWith("Patient-balanced")?"info":"neutral",size:"sm",children:r.name.startsWith("Patient-balanced")?"tested further":"no"})})]},r.name))})]})}),
u.jsx("p",{className:"legend-note",children:tab==="seeds"?"Inside the 4-model ensemble, patient-balanced LightGBM raised utility in all three seeds with detection and false alerts unchanged – the only change taken to confirmation.":tab==="alerts"?"No alert rule raises detection. A 12-hour notification cooldown cuts repeated false notifications by about 20% without changing who is alerted.":"No change raises patient-level detection beyond run-to-run variation (about ±1 point)."})]}),
u.jsxs("div",{className:"grid grid--lab-top",children:[
u.jsxs(pe,{title:"Confirmation on dev_confirm",eyebrow:"scored once · both systems retrained without these patients · rule committed beforehand",children:[u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[
u.jsx("thead",{children:u.jsxs("tr",{children:[u.jsx("th",{scope:"col",children:"Measure"}),u.jsx("th",{scope:"col",className:"is-right",children:"Reference"}),u.jsx("th",{scope:"col",className:"is-right",children:"Proposed"}),u.jsx("th",{scope:"col",className:"is-right",children:"Δ [95% CI]"})]})}),
u.jsx("tbody",{children:cmp.map(([n,a,b,x,isP])=>u.jsxs("tr",{children:[u.jsx("td",{children:n}),u.jsx("td",{className:"is-right num mono",children:isP?pct(a):a.toFixed(3)}),u.jsx("td",{className:"is-right num mono",children:isP?pct(b):b.toFixed(3)}),
u.jsx("td",{className:"is-right num mono",children:isP?`${pts(x.mean)} [${pts(x.ci[0])}, ${pts(x.ci[1])}]`:`+${x.mean.toFixed(3)} [${x.ci[0].toFixed(3)}, ${x.ci[1].toFixed(3)}]`})]},n))})]})}),
u.jsx("ul",{className:"fed-list",style:{marginTop:12},children:crit.map(([n,ok])=>u.jsxs("li",{children:[u.jsx("span",{className:`fed-list__tag ${ok?"fed-list__tag--ok":"fed-list__tag--no"} mono`,children:ok?"met":"not met"}),n]},n))}),
u.jsx("p",{className:"legend-note",children:C.accepted?"All criteria met: the proposed system is adopted. The gain is in when and how usefully the alert comes, not in how many patients are caught.":"Not all criteria met: the Phase-III model is kept."})]}),
u.jsxs(pe,{title:"Targets vs what the data supports",eyebrow:"Phase IV proposed · dev_confirm · both hospitals",children:[u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[
u.jsx("thead",{children:u.jsxs("tr",{children:[u.jsx("th",{scope:"col",children:"Measure"}),u.jsx("th",{scope:"col",className:"is-right",children:"Target"}),u.jsx("th",{scope:"col",className:"is-right",children:"Reached"})]})}),
u.jsx("tbody",{children:D.targets.map(t=>u.jsxs("tr",{children:[u.jsx("td",{children:t.name}),u.jsx("td",{className:"is-right mono muted",children:t.target}),u.jsx("td",{className:"is-right num mono",children:t.pct?pct(t.value):t.value.toFixed(3)})]},t.name))})]})}),
u.jsx("p",{className:"legend-note",children:"About 40% of missed patients show no rising risk in the 39 hourly variables; reaching 80% detection would mean false alerts for about a third of non-sepsis patients. Data that would close the gap:"}),
u.jsx("ul",{className:"fed-rules",children:D.data_needed.map(x=>u.jsx("li",{children:x},x))})]})]}),
u.jsxs(pe,{title:"Final performance by hospital",eyebrow:"thresholds fixed on validation · patient-level and hourly metrics reported separately · 95% CI in grey",actions:u.jsx("div",{className:"segmented segmented--lab fed-seg",role:"tablist","aria-label":"System and cohort",children:SYS.map(([k,l])=>u.jsx("button",{type:"button",role:"tab","aria-selected":sys===k,className:sys===k?"is-active":"",onClick:()=>setSys(k),children:l},k))}),children:[
u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[u.jsx("thead",{children:u.jsxs("tr",{children:[u.jsx("th",{scope:"col",children:"Patient level"}),
...["Detected / missed","Before onset","≥ 3 h","≥ 6 h","≥ 9 h","≥ 12 h","In 12 h before","Median warning","False-alert rate","False notif. /100 pt-days (none · 12 h cooldown)","Utility"].map(h=>u.jsx("th",{scope:"col",className:"is-right",children:h},h))]})}),
u.jsx("tbody",{children:["A","B","both"].map(h=>{const m=F[h];return u.jsxs("tr",{className:h==="both"?"row-total":"",children:[u.jsx("td",{children:HL[h]}),
u.jsx("td",{className:"is-right num mono",children:`${m.detected} / ${m.missed}`}),u.jsxs("td",{className:"is-right num mono",children:[pct(m.det),u.jsx("span",{className:"p3-ci",children:ci(m.det_ci)})]}),
...[m.det3,m.det6,m.det9,m.det12,m.w12].map((v,i)=>u.jsx("td",{className:"is-right num mono",children:pct(v)},i)),u.jsx("td",{className:"is-right num mono",children:`${m.median_h.toFixed(0)} h`}),
u.jsxs("td",{className:"is-right num mono",children:[pct(m.fa),u.jsx("span",{className:"p3-ci",children:ci(m.fa_ci)})]}),u.jsx("td",{className:"is-right num mono",children:`${m.notif.toFixed(1)} · ${m.notif12.toFixed(1)}`}),
u.jsxs("td",{className:"is-right num mono",children:[m.utility.toFixed(3),u.jsx("span",{className:"p3-ci",children:`${m.utility_ci[0].toFixed(3)}–${m.utility_ci[1].toFixed(3)}`})]})]},h)})})]})}),
u.jsx("div",{className:"table-wrap",style:{marginTop:14},children:u.jsxs("table",{className:"table table--dense",children:[u.jsx("thead",{children:u.jsxs("tr",{children:[u.jsx("th",{scope:"col",children:"Hourly (all hours)"}),
...["TP","FN","FP","TN","Accuracy","Sensitivity","Specificity","Precision","F1","NPV","AUROC","AUPRC","Calib. error"].map(h=>u.jsx("th",{scope:"col",className:"is-right",children:h},h))]})}),
u.jsx("tbody",{children:["A","B","both"].map(h=>{const m=F[h],q=m.confusion;return u.jsxs("tr",{className:h==="both"?"row-total":"",children:[u.jsx("td",{children:HL[h]}),
...[q.tp,q.fn,q.fp,q.tn].map((v,i)=>u.jsx("td",{className:"is-right num mono",children:v.toLocaleString()},"c"+i)),
...[m.acc,m.sens,m.spec,m.prec].map((v,i)=>u.jsx("td",{className:"is-right num mono",children:pct(v)},"r"+i)),u.jsx("td",{className:"is-right num mono",children:m.f1.toFixed(3)}),
u.jsx("td",{className:"is-right num mono",children:pct(m.npv,2)}),u.jsx("td",{className:"is-right num mono",children:m.auroc.toFixed(3)}),u.jsx("td",{className:"is-right num mono",children:m.auprc.toFixed(3)}),
u.jsx("td",{className:"is-right num mono",children:m.ece.toFixed(4)})]},h)})})]})}),
u.jsx("p",{className:"legend-note",children:"Patient level counts every patient: a sepsis patient is detected if any alert comes before onset; a non-sepsis patient is a false alert if any alert ever fires. Hourly metrics score every ICU hour. dev_confirm is the only unexposed cohort; the lockbox and test sets were used for reporting in Phase III."})]})]})}
'''.strip().replace("__P4JSON__", J(d))
a = s.index("function jle(")
s = s[:a] + PAGE + s[a:]
sub('u.jsx(Le,{path:"early-detection",element:u.jsx(P3Page__,{})}),',
    'u.jsx(Le,{path:"early-detection",element:u.jsx(P3Page__,{})}),u.jsx(Le,{path:"optimisation",element:u.jsx(P4Page__,{})}),')
sub('{to:"/ml/early-detection",label:"Early Detection",icon:bL},', '{to:"/ml/early-detection",label:"Early Detection",icon:bL},{to:"/ml/optimisation",label:"Optimisation",icon:hA},')
sub('[/^\\/ml\\/early-detection$/,"Early Detection"],', '[/^\\/ml\\/early-detection$/,"Early Detection"],[/^\\/ml\\/optimisation$/,"Optimisation"],')
open(JS, "w", encoding="utf-8").write(s)
print("patched", JS)

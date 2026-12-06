"""Phase-V portal update: a "Reliable Alerts" page in the ML workspace – operating points, uncertainty
and data-sufficiency checks, the Phase-V agents on validation patients (risk history, explanation,
warnings), the early-onset experiments and the re-verification. Runs after phase4_portal_patch.py.

    python tools/phase5_portal_data.py
    python tools/phase5_portal_patch.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JS = os.path.join(ROOT, "assets", "index-3468f964.js")
s = open(JS, encoding="utf-8").read()
if "P4Page__" not in s:
    sys.exit("run tools/phase4_portal_patch.py first")
if "P5Page__" in s:
    sys.exit("bundle already has the Phase-V page")
d = json.load(open(os.path.join(ROOT, "tools", "portal_data", "phase5.json"), encoding="utf-8"))
J = lambda o: json.dumps(o, ensure_ascii=False, separators=(",", ":"))


def sub(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        sys.exit(f"expected {count} match(es), found {n}: {old[:90]!r}")
    s = s.replace(old, new)


PAGE = r'''
const P5__=__P5JSON__;
function P5Page__(){const D=P5__,[pid,setPid]=E.useState(D.patients[0].id),pct=(v,n=1)=>v==null?"—":`${(v*100).toFixed(n)}%`,
pts=v=>`${v>=0?"+":"−"}${Math.abs(v*100).toFixed(1)}`,O=D.operating_points,o15=O.find(x=>x.budget===15),o30=O.find(x=>x.budget===30),
P=D.patients.find(x=>x.id===pid),hist=P.risk.map((r,i)=>({hour:i+1,risk:r})),UH=D.uncertainty.find(x=>x.level==="high"),UL=D.uncertainty.find(x=>x.level==="low"),
S6=D.sufficiency.find(x=>x.group.startsWith("first")),SL=D.sufficiency.find(x=>x.group.startsWith("later"));
return u.jsxs("div",{className:"page page--lab",children:[
u.jsx(zt,{variant:"lab",eyebrow:"phase v · reliable alerts and agent integration",title:"Reliable Alerts",subtitle:"How many sepsis patients are warned at each false-alert budget, how certain each prediction is, when data is too scarce to trust a low score, and what the integrated agents show for a real patient.",
meta:u.jsxs(u.Fragment,{children:[u.jsxs("span",{className:"mono",children:["model: ",D.model_version," · fallback: phase III locked"]}),u.jsxs("span",{className:"mono",children:["version ",D.version]})]})}),
u.jsxs("div",{className:"lab-metrics",children:[
u.jsx(Hi,{icon:bL,label:"warned_at_15pct_false_alerts",value:pct(o15.det),note:`dev_confirm · ${pct(o15.fa)} non-sepsis patients alerted`,accent:!0}),
u.jsx(Hi,{icon:dO,label:"warned_at_30pct_false_alerts",value:pct(o30.det),note:`${pct(o30.det6)} at least 6 h before onset`}),
u.jsx(Hi,{icon:Nh,label:"high_uncertainty_signal",value:`${(UH.sepsis_hour_rate/UL.sepsis_hour_rate).toFixed(1)}×`,note:`sepsis-hour rate when the models disagree (${pct(UH.sepsis_hour_rate)} vs ${pct(UL.sepsis_hour_rate)})`}),
u.jsx(Hi,{icon:ML,label:"first_6_hours",value:pct(S6.sensitivity_in_group),note:`of sepsis hours caught (later hours ${pct(SL.sensitivity_in_group)}) → insufficient-data warning`}),
u.jsx(Hi,{icon:Ek,label:"reproduced_exactly",value:`${D.verify.filter(v=>v.ok).length}/${D.verify.length}`,note:"checks on re-downloaded PhysioNet data"}),
u.jsx(Hi,{icon:hA,label:"early_onset_experiments",value:"0 adopted",note:"3 ideas × 3 seeds · Phase IV retained"}),
u.jsx(Hi,{icon:Rk,label:"agent_features",value:"7",note:"risk history · uncertainty · data check · explanation · cooldown · monitor · fallback"}),
u.jsx(Hi,{icon:EL,label:"assessment_time",value:`${(D.latency.assessment_with_explanation_median/1000).toFixed(1)} s`,note:`with explanation · ${(D.latency.assessment_without_explanation_median/1000).toFixed(1)} s without`})]}),
u.jsxs("div",{className:"grid grid--lab-top",children:[
u.jsxs(pe,{title:"Choosing the operating point",eyebrow:"thresholds fixed on validation · measured once on dev_confirm (3,291 patients)",children:[u.jsx(Dt,{width:"100%",height:250,children:u.jsxs(lu,{data:O,margin:{top:12,right:16,left:-6,bottom:8},children:[
u.jsx(Ot,{...Lt}),u.jsx(it,{dataKey:"fa",type:"number",domain:[.08,.32],ticks:O.map(x=>x.fa),tickFormatter:x=>`${(x*100).toFixed(1)}%`,...Me}),u.jsx(Je,{domain:[0,1],tickFormatter:x=>`${Math.round(x*100)}%`,...Me,width:44}),
u.jsx(Xe,{content:u.jsx(Xt,{labelFormatter:x=>`${pct(x)} false alerts`,formatter:x=>pct(x)})}),u.jsx(Or,{wrapperStyle:{fontSize:11,color:"#8b97a3"}}),
u.jsx(hn,{type:"linear",dataKey:"det",name:"Warned before onset",stroke:"#3fdcc8",strokeWidth:2.2,dot:{r:3}}),u.jsx(hn,{type:"linear",dataKey:"det6",name:"≥ 6 h before onset",stroke:"#4e9bf0",strokeWidth:2,dot:{r:3}}),
u.jsx(hn,{type:"linear",dataKey:"early",name:"Onset ≤ 24 h",stroke:"#f0a73a",strokeWidth:2,strokeDasharray:"5 3",dot:{r:3}})]})}),
u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[u.jsx("thead",{children:u.jsxs("tr",{children:[u.jsx("th",{scope:"col",children:"Budget"}),...["False alerts","Warned","≥ 6 h","In 12 h","Onset ≤ 24 h","Later onset","Utility"].map(h=>u.jsx("th",{scope:"col",className:"is-right",children:h},h))]})}),
u.jsx("tbody",{children:O.map(x=>u.jsxs("tr",{className:x.budget===15?"row-production":"",children:[u.jsx("td",{className:"mono",children:`${x.budget}%`}),...[x.fa,x.det,x.det6,x.w12,x.early,x.late].map((v,i)=>u.jsx("td",{className:"is-right num mono",children:pct(v)},i)),u.jsx("td",{className:"is-right num mono",children:x.utility.toFixed(3)})]},x.budget))})]})}),
u.jsx("p",{className:"legend-note",children:"15% is the primary setting. A hospital that accepts more alerts warns more patients – the choice is clinical, not technical."})]}),
u.jsxs(pe,{title:"Can the prediction be trusted?",eyebrow:"dev_confirm patient-hours · uncertainty = spread of the four calibrated models",children:[
u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[u.jsx("thead",{children:u.jsxs("tr",{children:[u.jsx("th",{scope:"col",children:"Uncertainty"}),u.jsx("th",{scope:"col",className:"is-right",children:"Patient-hours"}),u.jsx("th",{scope:"col",className:"is-right",children:"Sepsis-hour rate"}),u.jsx("th",{scope:"col",className:"is-right",children:"Alert precision"})]})}),
u.jsx("tbody",{children:D.uncertainty.map(x=>u.jsxs("tr",{children:[u.jsx("td",{children:x.level}),u.jsx("td",{className:"is-right num mono",children:x.patient_hours.toLocaleString()}),u.jsx("td",{className:"is-right num mono",children:pct(x.sepsis_hour_rate)}),u.jsx("td",{className:"is-right num mono",children:pct(x.alert_precision)})]},x.level))})]})}),
u.jsx("div",{className:"table-wrap",style:{marginTop:12},children:u.jsxs("table",{className:"table table--dense",children:[u.jsx("thead",{children:u.jsxs("tr",{children:[u.jsx("th",{scope:"col",children:"Data available"}),u.jsx("th",{scope:"col",className:"is-right",children:"Patient-hours"}),u.jsx("th",{scope:"col",className:"is-right",children:"Sepsis hours caught"}),u.jsx("th",{scope:"col",className:"is-right",children:"Alert precision"})]})}),
u.jsx("tbody",{children:D.sufficiency.map(x=>u.jsxs("tr",{children:[u.jsx("td",{children:x.group}),u.jsx("td",{className:"is-right num mono",children:x.patient_hours.toLocaleString()}),u.jsx("td",{className:"is-right num mono",children:pct(x.sensitivity_in_group)}),u.jsx("td",{className:"is-right num mono",children:pct(x.alert_precision)})]},x.group))})]})}),
u.jsx("p",{className:"legend-note",children:"When the models disagree the risk of sepsis is several times higher, so uncertainty is shown with every prediction. Early in a stay the agents warn that a low score is NOT evidence that the patient is safe."})]})]}),
u.jsxs(pe,{title:"The Phase-V agents on a real patient",eyebrow:"validation patients · hourly risk from the first ICU hour, explanation at the latest hour",actions:u.jsx("div",{className:"segmented segmented--lab fed-seg",role:"tablist","aria-label":"Patient",children:D.patients.map(x=>u.jsx("button",{type:"button",role:"tab","aria-selected":pid===x.id,className:pid===x.id?"is-active":"",onClick:()=>setPid(x.id),children:x.label},x.id))}),children:[
u.jsxs("div",{className:"grid grid--lab-top",children:[u.jsxs("div",{children:[u.jsx(Dt,{width:"100%",height:240,children:u.jsxs(lu,{data:hist,margin:{top:10,right:16,left:-6,bottom:8},children:[
u.jsx(Ot,{...Lt}),u.jsx(it,{dataKey:"hour",type:"number",domain:[1,hist.length],tickFormatter:x=>`h${x}`,...Me}),u.jsx(Je,{tickFormatter:x=>`${(x*100).toFixed(0)}%`,...Me,width:44}),
u.jsx(Xe,{content:u.jsx(Xt,{labelFormatter:x=>`ICU hour ${x}`,formatter:x=>pct(x,2)})}),
u.jsx(ar,{y:D.threshold,stroke:"#f07a8a",strokeDasharray:"4 3",label:{value:"alert threshold",fill:"#f07a8a",fontSize:10,position:"insideTopLeft"}}),
...(P.onset?[u.jsx(ar,{x:P.onset,stroke:"#8b97a3",strokeDasharray:"2 3",label:{value:"sepsis onset",fill:"#8b97a3",fontSize:10,position:"insideTopRight"}},"on")]:[]),
u.jsx(hn,{type:"linear",dataKey:"risk",name:"Risk",stroke:"#3fdcc8",strokeWidth:2.2,dot:!1})]})}),
u.jsxs("div",{className:"md-facts",children:[u.jsx(Ki,{label:"risk_now",value:`${P.risk_percent.toFixed(2)}%`,hint:P.alert?"above threshold · alert":"below threshold"}),
u.jsx(Ki,{label:"uncertainty",value:P.uncertainty.level,hint:`member spread ${(P.uncertainty.sd*100).toFixed(2)} points`}),
u.jsx(Ki,{label:"notifications",value:P.notifications.length?P.notifications.map(n=>`h${n}`).join(", "):"none",hint:"12 h cooldown between notifications"})]})]}),
u.jsxs("div",{children:[u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[u.jsx("thead",{children:u.jsxs("tr",{children:[u.jsx("th",{scope:"col",children:"What moved the risk"}),u.jsx("th",{scope:"col",className:"is-right",children:"Attribution"}),u.jsx("th",{scope:"col",children:"Effect"})]})}),
u.jsx("tbody",{children:P.factors.map(f=>u.jsxs("tr",{children:[u.jsx("td",{children:f.name}),u.jsx("td",{className:"is-right num mono",children:f.score.toFixed(3)}),u.jsx("td",{children:u.jsx(Ke,{tone:f.score>0?"warning":"success",size:"sm",children:f.effect})})]},f.variable))})]})}),
u.jsx("ul",{className:"fed-rules",children:[...P.observations.map(x=>"Observation: "+x),...P.missing.map(x=>"Data: "+x),...P.guidance].map((x,i)=>u.jsx("li",{children:x},i))}),
u.jsx("p",{className:"legend-note",children:"Tree SHAP (XGBoost, LightGBM) and integrated gradients (Event-LSTM, Transformer) combined by ensemble weight. Attributions show what moved the model's score, not clinical cause. Research use only."})]})]})]}),
u.jsxs("div",{className:"grid grid--lab-top",children:[
u.jsxs(pe,{title:"Early-onset experiments",eyebrow:"validation · inside the 4-model ensemble · Δ warned before onset vs Phase IV, 3 seeds",children:[u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[
u.jsx("thead",{children:u.jsxs("tr",{children:[u.jsx("th",{scope:"col",children:"Idea"}),...["Seed 0","Seed 1","Seed 2"].map(h=>u.jsx("th",{scope:"col",className:"is-right",children:h},h))]})}),
u.jsx("tbody",{children:D.experiments.map(x=>u.jsxs("tr",{children:[u.jsx("td",{children:x.name}),...x.seeds.map((r,i)=>u.jsxs("td",{className:"is-right num mono",children:[pts(r.d),u.jsx("span",{className:"p3-ci",children:`${pts(r.lo)}, ${pts(r.hi)}`})]},i))]},x.name))})]})}),
u.jsx("p",{className:"legend-note",children:D.decision+" The early/late experts were positive in every seed and are the lead to re-test with more early-onset patients."})]}),
u.jsxs(pe,{title:"Re-verified on fresh data",eyebrow:"new machine · PhysioNet re-downloaded · saved models re-scored",children:[u.jsx("ul",{className:"fed-list",children:D.verify.map(v=>u.jsxs("li",{children:[u.jsx("span",{className:`fed-list__tag ${v.ok?"fed-list__tag--ok":"fed-list__tag--no"} mono`,children:v.ok?"exact":"check"}),`${v.item}: ${v.value}`]},v.item))}),
u.jsx("p",{className:"legend-note",children:"Every earlier result reproduces exactly; the Phase-IV and Phase-III models are stored as verified, versioned bundles, with Phase III as the automatic fallback."})]})]})]})}
'''.strip().replace("__P5JSON__", J(d))
a = s.index("function jle(")
s = s[:a] + PAGE + s[a:]
sub('u.jsx(Le,{path:"optimisation",element:u.jsx(P4Page__,{})}),', 'u.jsx(Le,{path:"optimisation",element:u.jsx(P4Page__,{})}),u.jsx(Le,{path:"reliable-alerts",element:u.jsx(P5Page__,{})}),')
sub('{to:"/ml/optimisation",label:"Optimisation",icon:hA},', '{to:"/ml/optimisation",label:"Optimisation",icon:hA},{to:"/ml/reliable-alerts",label:"Reliable Alerts",icon:Nh},')
sub('[/^\\/ml\\/optimisation$/,"Optimisation"],', '[/^\\/ml\\/optimisation$/,"Optimisation"],[/^\\/ml\\/reliable-alerts$/,"Reliable Alerts"],')
open(JS, "w", encoding="utf-8").write(s)
print("patched", JS)

"""Phase-III portal update: an "Early Detection" page in the ML workspace with the locked
Phase-III evaluation, the validation-only optimisation steps and the corrections, plus labels on
the Phase-II pages that counted only patients with at least 16 hours in the ICU.

Runs on the bundle after tools/phase2_portal_patch.py. Every replacement must match exactly once.

    python tools/phase3_portal_data.py     # results -> tools/portal_data/phase3.json
    python tools/phase3_portal_patch.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JS = os.path.join(ROOT, "assets", "index-3468f964.js")
CSS = os.path.join(ROOT, "assets", "index-eb46f456.css")
MARK = "P3Page__"

s = open(JS, encoding="utf-8").read()
if "FedPage__" not in s:
    sys.exit("run tools/phase2_portal_patch.py first")
if MARK in s:
    sys.exit("bundle already has the Phase-III page")
d = json.load(open(os.path.join(ROOT, "tools", "portal_data", "phase3.json"), encoding="utf-8"))
J = lambda o: json.dumps(o, ensure_ascii=False, separators=(",", ":"))


def sub(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        sys.exit(f"expected {count} match(es), found {n}: {old[:90]!r}")
    s = s.replace(old, new)


# ------------------------------------------------------------------ 1. Phase-II figures that skipped short stays
sub('["Patients detected",ui(r.patient_detection_rate),`${r.detected_sepsis_patients}/${r.total_sepsis_patients} sepsis patients · ${ui(r.detection_rate_at_least_6h)} ≥ 6 h early`]',
    '["Patients detected",ui(r.patient_detection_rate),`${r.detected_sepsis_patients}/${r.total_sepsis_patients} sepsis patients with ≥ 16 h in ICU · '
    '${ui(r.detection_rate_at_least_6h)} ≥ 6 h early · all patients: Early Detection page`]')
sub('u.jsx(Hi,{icon:bL,label:"flagged_early",value:pct(fl.fed),note:`${fl.fed_n} sepsis patients before onset`}),',
    'u.jsx(Hi,{icon:bL,label:"flagged_early",value:pct(fl.fed),note:`${fl.fed_n} with ≥ 16 h in ICU · ${P3__.phase2_all.flagged}/${P3__.phase2_all.sepsis} of all sepsis patients`}),')
sub('u.jsx(Hi,{icon:ML,label:"false_alert_patients",value:pct(fa.fed),note:`${fa.fed_n} patients without sepsis`})',
    'u.jsx(Hi,{icon:ML,label:"false_alert_patients",value:pct(fa.fed),note:`${fa.fed_n} with ≥ 16 h in ICU · ${P3__.phase2_all.fa}/${P3__.phase2_all.non_sepsis.toLocaleString()} of all`})')
sub('"metric":"Sepsis patients flagged early"', '"metric":"Sepsis patients flagged early (stays ≥ 16 h)"')
sub('"metric":"Non-sepsis patients with a false alert"', '"metric":"Non-sepsis patients with a false alert (stays ≥ 16 h)"')
sub('hint:`${h.test_metrics.flagged} sepsis patients · median ${h.test_metrics.median_lead_h} h ahead`',
    'hint:`${h.test_metrics.flagged} sepsis patients with ≥ 16 h in ICU · median ${h.test_metrics.median_lead_h} h ahead`')

# ------------------------------------------------------------------ 2. Early Detection page
PAGE = r'''
const P3__=__P3JSON__;
function P3Page__(){const D=P3__,[mode,setMode]=E.useState("fa_15"),[step,setStep]=E.useState("step5"),
pct=(v,n=1)=>v==null?"—":`${(v*100).toFixed(n)}%`,ci=c=>c?`${(c[0]*100).toFixed(1)}–${(c[1]*100).toFixed(1)}`:"",
pts=v=>`${v>=0?"+":"−"}${Math.abs(v*100).toFixed(1)}`,hl=h=>h==="both"?"Both hospitals":`Hospital ${h}`,
get=(c,h,m="fa_15")=>D.patient[m].find(r=>r.cohort===c&&r.hospital===h),L=get("lock","both"),T=get("test","both"),V=get("val","both"),
S=D.steps.find(x=>x.id===step),P2=D.phase2_all,
bars=["val","lock","test"].map(c=>({name:D.cohort_names[c].split(" ")[0],A:get(c,"A").flagged,B:get(c,"B").flagged,both:get(c,"both").flagged})),
COL={A:"#3fdcc8",B:"#4e9bf0",both:"#e3c94e"},
cell=(v,c)=>u.jsxs("td",{className:"is-right num mono",children:[pct(v),c?u.jsx("span",{className:"p3-ci",children:ci(c)}):null]});
return u.jsxs("div",{className:"page page--lab",children:[
u.jsx(zt,{variant:"lab",eyebrow:"phase iii · early detection",title:"Early Detection",subtitle:"Every patient is scored from ICU hour 1. All optimisation used validation patients only; the locked system was then evaluated once on an untouched lockbox cohort and on the test set.",
meta:u.jsxs(u.Fragment,{children:[u.jsxs("span",{className:"mono",children:["objective: ",D.objective]}),u.jsxs("span",{className:"mono",children:["ensemble: ",D.locked.members.join(" + ")]}),u.jsxs("span",{className:"mono",children:["version ",D.version]})]})}),
u.jsxs("div",{className:"lab-metrics",children:[
u.jsx(Hi,{icon:bL,label:"lockbox_flagged_early",value:pct(L.flagged),note:`95% CI ${ci(L.flagged_ci)}% · ${L.sepsis} sepsis patients never seen before`,accent:!0}),
u.jsx(Hi,{icon:dO,label:"lockbox_6h_early",value:pct(L.flagged6),note:`flagged ≥ 6 h before onset · CI ${ci(L.flagged6_ci)}%`}),
u.jsx(Hi,{icon:ML,label:"lockbox_false_alerts",value:pct(L.fa),note:`of ${L.non_sepsis.toLocaleString()} non-sepsis patients · target ≤ 15%`}),
u.jsx(Hi,{icon:Nh,label:"lockbox_utility",value:L.utility.toFixed(3),note:`official PhysioNet 2019 score · CI ${L.utility_ci[0].toFixed(3)}–${L.utility_ci[1].toFixed(3)}`}),
u.jsx(Hi,{icon:bL,label:"test_flagged_early",value:pct(T.flagged),note:`95% CI ${ci(T.flagged_ci)}% · ${T.sepsis} sepsis patients`}),
u.jsx(Hi,{icon:ML,label:"test_false_alerts",value:pct(T.fa),note:`of ${T.non_sepsis.toLocaleString()} non-sepsis patients`}),
u.jsx(Hi,{icon:hA,label:"phase2_same_patients",value:pct(P2.flagged/P2.sepsis),note:`Phase II on all test patients · ${P2.flagged}/${P2.sepsis} flagged · ${pct(P2.fa/P2.non_sepsis)} false alerts`}),
u.jsx(Hi,{icon:Ek,label:"changes_adopted",value:"none",note:"no feature, imbalance or federated change beat run-to-run variation"})]}),
u.jsxs(pe,{title:"Patient-level results",eyebrow:"thresholds chosen on validation, per hospital · 95% interval in grey (patient bootstrap)",
actions:u.jsx("div",{className:"segmented segmented--lab fed-seg",role:"tablist","aria-label":"Alert mode",children:D.modes.map(m=>u.jsx("button",{type:"button",role:"tab","aria-selected":mode===m.id,className:mode===m.id?"is-active":"",onClick:()=>setMode(m.id),children:m.name},m.id))}),children:[
u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[u.jsx("thead",{children:u.jsxs("tr",{children:[
u.jsx("th",{scope:"col",children:"Cohort"}),u.jsx("th",{scope:"col",children:"Hospital"}),u.jsx("th",{scope:"col",className:"is-right",children:"Sepsis · non-sepsis"}),
u.jsx("th",{scope:"col",className:"is-right",children:"Flagged before onset"}),u.jsx("th",{scope:"col",className:"is-right",children:"≥ 6 h before onset"}),
u.jsx("th",{scope:"col",className:"is-right",children:"Non-sepsis false alerts"}),u.jsx("th",{scope:"col",className:"is-right",children:"Utility"}),u.jsx("th",{scope:"col",className:"is-right",children:"Threshold"})]})}),
u.jsx("tbody",{children:D.patient[mode].map(r=>u.jsxs("tr",{className:r.hospital==="both"?(r.cohort==="lock"?"row-production":"row-total"):"",children:[
u.jsx("td",{children:r.hospital==="A"?D.cohort_names[r.cohort]:""}),u.jsx("td",{children:hl(r.hospital)}),
u.jsx("td",{className:"is-right num mono",children:`${r.sepsis.toLocaleString()} · ${r.non_sepsis.toLocaleString()}`}),
cell(r.flagged,r.flagged_ci),cell(r.flagged6,r.flagged6_ci),cell(r.fa,r.fa_ci),
u.jsxs("td",{className:"is-right num mono",children:[r.utility.toFixed(3),u.jsx("span",{className:"p3-ci",children:`${r.utility_ci[0].toFixed(3)}–${r.utility_ci[1].toFixed(3)}`})]}),
u.jsx("td",{className:"is-right num mono muted",children:r.hospital==="both"?"":D.locked.thresholds[r.hospital][mode].toFixed(3)})]},r.cohort+r.hospital))})]})}),
u.jsx("p",{className:"legend-note",children:"Every patient counts, including stays shorter than 16 hours. Onset is 6 hours after the first positive label. The lockbox is the independent result; the test set had been used for reporting in earlier Phase-III steps. Validation scores are cross-fitted (out-of-fold)."})]}),
u.jsxs("div",{className:"grid grid--lab-top",children:[
u.jsxs(pe,{title:"Flagged before onset by cohort",eyebrow:"FA-15 mode · share of sepsis patients",children:[u.jsx(Dt,{width:"100%",height:260,children:u.jsxs(ia,{data:bars,margin:{top:16,right:12,left:-6,bottom:4},children:[
u.jsx(Ot,{...Lt,vertical:!1}),u.jsx(it,{dataKey:"name",type:"category",...Me}),u.jsx(Je,{domain:[0,1],tickFormatter:x=>`${Math.round(x*100)}%`,...Me,width:44}),
u.jsx(Xe,{cursor:{fill:"rgba(255,255,255,0.03)"},content:u.jsx(Xt,{formatter:x=>pct(x)})}),u.jsx(Or,{wrapperStyle:{fontSize:11,color:"#8b97a3"}}),
...["A","B","both"].map(k=>u.jsx(tn,{dataKey:k,name:hl(k),fill:COL[k],fillOpacity:.85,radius:[3,3,0,0],animationDuration:700,children:u.jsx(Hn,{dataKey:k,position:"top",formatter:x=>`${Math.round(x*100)}`,className:"bar-label"})},k))]})}),
u.jsx("p",{className:"legend-note",children:"Hospital B detects more sepsis patients than Hospital A at the same false-alert rate in every cohort, so thresholds are set per hospital."})]}),
u.jsxs(pe,{title:"Hourly metrics",eyebrow:"FA-15 mode · precision is at the threshold, AUPRC over all thresholds",children:[u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[
u.jsx("thead",{children:u.jsxs("tr",{children:[u.jsx("th",{scope:"col",children:"Cohort"}),u.jsx("th",{scope:"col",children:"Hours"}),u.jsx("th",{scope:"col",className:"is-right",children:"Sens."}),u.jsx("th",{scope:"col",className:"is-right",children:"Spec."}),u.jsx("th",{scope:"col",className:"is-right",children:"Precision"}),u.jsx("th",{scope:"col",className:"is-right",children:"AUPRC"}),u.jsx("th",{scope:"col",className:"is-right",children:"AUROC"})]})}),
u.jsx("tbody",{children:D.hourly.filter(r=>r.cohort!=="val").map(r=>u.jsxs("tr",{children:[u.jsx("td",{children:`${D.cohort_names[r.cohort].split(" ")[0]} · ${r.hospital}`}),u.jsx("td",{className:"mono",children:r.hours==="all_hours"?"all":"≥ 16"}),
u.jsx("td",{className:"is-right num mono",children:pct(r.sens)}),u.jsx("td",{className:"is-right num mono",children:pct(r.spec)}),u.jsx("td",{className:"is-right num mono",children:pct(r.prec)}),
u.jsx("td",{className:"is-right num mono",children:r.auprc.toFixed(3)}),u.jsx("td",{className:"is-right num mono",children:r.auroc.toFixed(3)})]},r.cohort+r.hospital+r.hours))})]})}),
u.jsx("p",{className:"legend-note",children:"Hourly figures always name their hours: \"≥ 16\" are the hours the Phase-II 16-hour system could score, \"all\" starts at hour 1. About 1 alerting hour in 10 is a sepsis hour; the patient-level false-alert rate is the clinical control."})]})]}),
u.jsxs(pe,{title:"Optimisation on validation patients",eyebrow:S.metric_note,actions:u.jsx("div",{className:"segmented segmented--lab fed-seg",role:"tablist","aria-label":"Step",children:D.steps.map(x=>u.jsx("button",{type:"button",role:"tab","aria-selected":step===x.id,className:step===x.id?"is-active":"",onClick:()=>setStep(x.id),children:x.label},x.id))}),children:[
u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[u.jsx("thead",{children:u.jsxs("tr",{children:[
u.jsx("th",{scope:"col",children:"Candidate"}),u.jsx("th",{scope:"col",className:"is-right",children:"Detection at FA-15"}),u.jsx("th",{scope:"col",className:"is-right",children:"Δ points [95% CI]"}),
u.jsx("th",{scope:"col",className:"is-right",children:"Network AUPRC"}),u.jsx("th",{scope:"col",className:"is-right",children:"AUPRC"}),u.jsx("th",{scope:"col",children:"Kept"})]})}),
u.jsxs("tbody",{children:[u.jsxs("tr",{className:"row-total",children:[u.jsx("td",{children:"Baseline"}),u.jsx("td",{className:"is-right num mono",children:pct(S.baseline.det)}),u.jsx("td",{className:"is-right mono",children:"—"}),u.jsx("td",{}),u.jsx("td",{className:"is-right num mono",children:S.baseline.auprc.toFixed(3)}),u.jsx("td",{children:u.jsx(Ke,{tone:"success",size:"sm",children:"kept"})})]}),
...S.rows.map(r=>u.jsxs("tr",{children:[u.jsx("td",{children:r.name}),u.jsx("td",{className:"is-right num mono",children:pct(r.det)}),
u.jsxs("td",{className:`is-right num mono ${r.lo>0?"tone-amber":""}`,children:[pts(r.delta),u.jsx("span",{className:"p3-ci",children:`${pts(r.lo)}, ${pts(r.hi)}`})]}),
u.jsx("td",{className:"is-right num mono muted",children:r.single_auprc!=null?r.single_auprc.toFixed(3):"—"}),u.jsx("td",{className:"is-right num mono",children:r.auprc.toFixed(3)}),
u.jsx("td",{children:u.jsx(Ke,{tone:"neutral",size:"sm",children:"no"})})]},r.name))]})]})}),
u.jsxs("p",{className:"legend-note",children:[u.jsx("strong",{children:"Decision: "}),S.decision," ",D.adoption_rule]})]}),
u.jsxs("div",{className:"grid grid--lab-top",children:[
u.jsxs(pe,{title:"Federated rounds",eyebrow:"validation AUROC of the global network · 20 rounds, learning rate 1e-3",children:[u.jsx(Dt,{width:"100%",height:260,children:u.jsxs(lu,{data:D.rounds,margin:{top:8,right:16,left:-6,bottom:12},children:[
u.jsx(Ot,{...Lt}),u.jsx(it,{dataKey:"round",type:"number",domain:[1,20],ticks:[1,5,10,15,20],tickFormatter:x=>`R${x}`,...Me}),u.jsx(Je,{domain:[.72,.82],ticks:[.72,.74,.76,.78,.8,.82],tickFormatter:x=>x.toFixed(2),...Me,width:44}),
u.jsx(Xe,{content:u.jsx(Xt,{labelFormatter:x=>`Round ${x}`,formatter:x=>Number(x).toFixed(4)})}),u.jsx(Or,{wrapperStyle:{fontSize:11,color:"#8b97a3"}}),
u.jsx(ar,{x:5,stroke:"#3fdcc8",strokeDasharray:"4 3",label:{value:"round 5 deployed",fill:"#3fdcc8",fontSize:10,position:"insideTopRight"}}),
u.jsx(hn,{type:"linear",dataKey:"event_lstm",name:"Event-LSTM",stroke:vi("event_lstm"),strokeWidth:2.2,dot:{r:2.5,fill:vi("event_lstm")},animationDuration:700}),
u.jsx(hn,{type:"linear",dataKey:"transformer",name:"Transformer",stroke:vi("transformer"),strokeWidth:2.2,dot:{r:2.5,fill:vi("transformer")},animationDuration:700})]})}),
u.jsx("p",{className:"legend-note",children:"Both networks peak at about round 5 and then over-fit, so more rounds or more local epochs do not help."})]}),
u.jsxs(pe,{title:"Locked configuration",eyebrow:"fixed and committed before the lockbox was opened",children:[u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[
u.jsx("thead",{children:u.jsxs("tr",{children:[u.jsx("th",{scope:"col",children:"Model"}),u.jsx("th",{scope:"col",className:"is-right",children:"Weight A"}),u.jsx("th",{scope:"col",className:"is-right",children:"Weight B"})]})}),
u.jsxs("tbody",{children:[D.locked.members.map(m=>u.jsxs("tr",{children:[u.jsx("td",{children:m}),u.jsx("td",{className:"is-right num mono",children:D.locked.weights.A[m].toFixed(3)}),u.jsx("td",{className:"is-right num mono",children:D.locked.weights.B[m].toFixed(3)})]},m)),
u.jsxs("tr",{className:"row-total",children:[u.jsx("td",{children:"FA-15 threshold"}),u.jsx("td",{className:"is-right num mono",children:D.locked.thresholds.A.fa_15.toFixed(4)}),u.jsx("td",{className:"is-right num mono",children:D.locked.thresholds.B.fa_15.toFixed(4)})]})]})]})}),
u.jsx("p",{className:"legend-note",children:"Weighted average of isotonic-calibrated outputs, fitted on validation patients. Networks: hour-1 Event-LSTM and Transformer from the unchanged federation (FedProx, signed updates, orchestrator checks); trees on the 258 Phase-II history features."})]})]}),
u.jsxs("div",{className:"grid grid--lab-top",children:[
u.jsxs(pe,{title:"Patient cohorts",eyebrow:"split by patient · no patient in two cohorts",children:[u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[
u.jsx("thead",{children:u.jsxs("tr",{children:[u.jsx("th",{scope:"col",children:"Cohort"}),u.jsx("th",{scope:"col",className:"is-right",children:"Hospital A"}),u.jsx("th",{scope:"col",className:"is-right",children:"Hospital B"}),u.jsx("th",{scope:"col",children:"Used for"})]})}),
u.jsx("tbody",{children:D.cohorts.map(c=>u.jsxs("tr",{className:c.id==="lock"?"row-production":"",children:[u.jsx("td",{children:c.name}),
...["A","B"].map(h=>u.jsx("td",{className:"is-right num mono",children:`${c[h].patients.toLocaleString()} (${c[h].sepsis_patients})`},h)),u.jsx("td",{className:"dim",children:c.use})]},c.id))})]})}),
u.jsx("p",{className:"legend-note",children:"Patients (sepsis patients). The lockbox is 15% of each hospital's training patients, set aside before any Phase-III model was trained on this split; the code refuses to load it outside the final evaluation."})]}),
u.jsxs(pe,{title:"Corrections to earlier figures",eyebrow:"what changed in how results are counted",children:[u.jsx("ul",{className:"p3-notes",children:D.corrections.map(c=>u.jsxs("li",{children:[u.jsx("strong",{children:c.title}),u.jsx("span",{children:c.text})]},c.title))})]})]})]})}
'''.strip().replace("__P3JSON__", J(d))
a = s.index("function jle(")
s = s[:a] + PAGE + s[a:]
sub('u.jsx(Le,{path:"federated",element:u.jsx(FedPage__,{})}),',
    'u.jsx(Le,{path:"federated",element:u.jsx(FedPage__,{})}),u.jsx(Le,{path:"early-detection",element:u.jsx(P3Page__,{})}),')
sub('{to:"/ml/federated",label:"Federated Learning",icon:Ek},', '{to:"/ml/federated",label:"Federated Learning",icon:Ek},{to:"/ml/early-detection",label:"Early Detection",icon:bL},')
sub('[/^\\/ml\\/federated$/,"Federated Learning"],', '[/^\\/ml\\/federated$/,"Federated Learning"],[/^\\/ml\\/early-detection$/,"Early Detection"],')
open(JS, "w", encoding="utf-8").write(s)

css = open(CSS, encoding="utf-8").read()
if ".p3-ci" not in css:
    css += (".p3-ci{display:block;font-size:var(--fs-2xs);color:var(--text-3,#6b7785);margin-top:1px}"
            ".p3-notes{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:12px;font-size:var(--fs-sm);color:var(--text-1)}"
            ".p3-notes li{display:flex;flex-direction:column;gap:3px;line-height:1.5}.p3-notes strong{color:var(--text-0);font-weight:600}")
    open(CSS, "w", encoding="utf-8").write(css)
print("patched", JS)

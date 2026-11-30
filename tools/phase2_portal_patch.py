"""Phase-II portal update: put the federated models and the federated learning unit into the
existing portal (no separate page or button).

  * model data (Models, Evaluation, ML Overview) -> the 8 federated models + each hospital's
    stacking ensemble, measured on both hospitals' test patients
  * Agent Network "Run analysis" -> 7 recorded runs of the 3-agent pipeline on the new models
  * new ML workspace page "Federated Learning" (/ml/federated): hospital units, the round
    process, rounds per architecture, orchestrator decisions, federated vs centralised
  * wording, chart axes and thresholds that referred to the Phase-I ensemble

The bundle has no source in this repository, so the patch works on the built file. Every
replacement must match exactly once (or the stated number of times), otherwise it stops.

    python tools/phase2_portal_patch.py            # reads tools/portal_data/*.json
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JS = os.path.join(ROOT, "assets", "index-3468f964.js")
CSS = os.path.join(ROOT, "assets", "index-eb46f456.css")
DATA = os.path.join(ROOT, "tools", "portal_data")
MARK = "FedPage__"

s = open(JS, encoding="utf-8").read()
if MARK in s:
    sys.exit("bundle already patched")
md = json.load(open(os.path.join(DATA, "modeldata.json"), encoding="utf-8"))
runs = json.load(open(os.path.join(DATA, "runs.json"), encoding="utf-8"))
fed = json.load(open(os.path.join(DATA, "fed.json"), encoding="utf-8"))
J = lambda o: json.dumps(o, ensure_ascii=False, separators=(",", ":"))


def sub(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        sys.exit(f"expected {count} match(es), found {n}: {old[:90]!r}")
    s = s.replace(old, new)


# ------------------------------------------------------------------ 1. model data block
a = s.index('const YI="')
b = s.index(',oD={generated_at:YI')
block = "const " + ",".join(f"{k}={J(md[k])}" for k in ("YI", "QI", "ZI", "JI", "eD", "tD", "nD", "rD", "iD", "aD", "sD"))
s = s[:a] + block + s[b:]

# ------------------------------------------------------------------ 2. recorded runs
a = s.index("jD=JSON.parse('")
b = s.index("'),SD={samples:jD}")
s = s[:a] + "jD=" + J(runs) + s[b + 2:]

# ------------------------------------------------------------------ 3. names, versions, colours
sub('"Sentinel Ensemble v1.0"', '"Federated Ensemble · fed-r5"', 6)
sub(" · Sentinel Ensemble v1.0 · 3/3 agents completed", " · Federated Ensemble (stacking, own hospital unit) · 3/3 agents completed")
sub(" ms · model Sentinel Ensemble v1.0. Agents completed: ", " ms · model Federated Ensemble (fed-r5, stacking). Agents completed: ")
sub('"sentinel-ensemble 1.0.0"', '"federated-ensemble fed-20261129-r5"', 2)
sub('version:"ensemble 1.0.0"', 'version:"federated ensemble fed-r5"')
sub('Ioe={ensemble:"#3fdcc8",lightgbm:"#4e9bf0",xgboost:"#8fb8ff",gru:"#f0a73a",lstm:"#d99a5b",random_forest:"#7f8fa0",'
    'logistic_regression:"#5f6b77",svm:"#6b7c8e",temporal_cnn:"#9aa6b2"}',
    'Ioe={ensemble:"#3fdcc8",xgb_ensemble5:"#4e9bf0",lightgbm:"#8fb8ff",lstm_deep_gbm:"#b48cf0",transformer:"#f0a73a",'
    'event_lstm:"#e3c94e",cnn_rnn:"#46c37b",mb_tcn:"#9aa6b2",lstm:"#f07a8a"}')
sub('["LR","RF","SVM","XGB","LGBM","LSTM","GRU","TCN"]', '["TCN","CNN-RNN","EV-LSTM","LSTM","TRF","XGB×5","LSTM+GBM","LGBM"]')

# agent definitions (Agent Network, Agent Infrastructure)
sub("applies the frozen imputer and scaler, and measures recent trends.",
    "applies its hospital's preprocessor (median and scale agreed through the federation), builds the 16 × 79 "
    "network input and 258 history features, and measures recent trends.")
sub('output:"Validated, standardised 16 × 39 window with quality report and trends"',
    'output:"Validated 16 × 79 window + 258 history features, quality report and trends"')
sub("Runs eight trained models, isotonic calibration and the weighted ensemble, decides the alert at threshold 0.047 "
    "and reports precision and sensitivity at that threshold.",
    "Runs the five federated networks and three shared tree models, calibrates each, combines them with the "
    "hospital's stacking meta-learner, decides the alert and risk category (Low / Moderate / High) at the "
    "hospital's own threshold (A 0.062 · B 0.056) and reports precision and sensitivity there.")
sub('input:"Standardised window",output:"Calibrated probability, per-model scores, alert decision"',
    'input:"Network window + history features",output:"Probability, risk category, per-model scores, alert decision"')
sub('baseLatency:120,cpu:42', 'baseLatency:38,cpu:42')

# ------------------------------------------------------------------ 4. ML overview
sub('subtitle:"Production model health, evaluation on the untouched PhysioNet 2019 test split, and agent execution."',
    'subtitle:"Federated model health across two hospital units, evaluation on both hospitals\' untouched PhysioNet 2019 '
    'test patients, and agent execution."')
sub('u.jsxs("span",{className:"mono",children:["threshold: ",e.production.threshold," (validation-selected)"]})',
    'u.jsxs("span",{className:"mono",children:["thresholds: A ",e.production.threshold_by_hospital.A," · B ",'
    'e.production.threshold_by_hospital.B," (validation-selected per hospital)"]})')
sub('note:`v${e.production.version} · ${p.filter(g=>g.weight>0).map(g=>`${g.name} ${Math.round(g.weight)}%`).join(" · ")}`',
    'note:`${e.production.version} · stacking over 8 federated models · one meta-learner per hospital`')
sub('note:`p95 ${kh(l.latency_ms.p95)} · 8 models, CPU, single window`',
    'note:`p95 ${kh(l.latency_ms.p95)} · preprocessing + 8 models, CPU, one window`')
sub('u.jsx(Hi,{icon:dO,label:"prediction_volume",value:e.dataset.test_windows+y,decimals:0,'
    'note:`test windows scored${y?` + ${y} lab runs`:""}`})',
    'u.jsx(Hi,{icon:dO,label:"federated_unit",value:`${FED__.hospitals.length} hospitals`,'
    'note:`${FED__.aggregation} · ${FED__.rounds} rounds · ${FED__.updates_accepted}/${FED__.updates_total} updates accepted`})')
sub('u.jsx(it,{type:"number",domain:[0,.1],tickFormatter:g=>g.toFixed(2),...Me})',
    'u.jsx(it,{type:"number",domain:[0,.15],tickFormatter:g=>g.toFixed(2),...Me})')
old_comp_start = 'u.jsxs(pe,{title:"Ensemble composition",eyebrow:"SLSQP weights on validation log-loss",children:['
old_comp_end = '"Models with weight 0 were evaluated and calibrated but add nothing once the others are combined."})]})'
a = s.index(old_comp_start)
b = s.index(old_comp_end, a) + len(old_comp_end)
assert s.count(old_comp_start) == 1 and b - a < 2000
s = s[:a] + (
    'u.jsxs(pe,{title:"Ensemble composition",eyebrow:"stacking meta-learner · coefficient on each model\'s log-odds",children:['
    'u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:['
    'u.jsx("thead",{children:u.jsxs("tr",{children:[u.jsx("th",{scope:"col",children:"Model"}),'
    'u.jsx("th",{scope:"col",className:"is-right",children:"Hospital A"}),u.jsx("th",{scope:"col",className:"is-right",children:"Hospital B"})]})}),'
    'u.jsxs("tbody",{children:[e.models.filter(g=>g.id!=="ensemble").map(g=>u.jsxs("tr",{children:[u.jsxs("td",{children:['
    'u.jsx("span",{className:"model-cell__swatch",style:{background:vi(g.id)},"aria-hidden":"true"})," ",g.name]}),'
    '["A","B"].map(k=>u.jsx("td",{className:`is-right num mono ${g.meta[k]<0?"tone-amber":""}`,children:(g.meta[k]>0?"+":"")+g.meta[k].toFixed(3)},k))]},g.id)),'
    'u.jsxs("tr",{className:"row-total",children:[u.jsx("td",{children:"Intercept"}),["A","B"].map(k=>u.jsx("td",'
    '{className:"is-right num mono",children:e.production.meta[k].intercept.toFixed(3)},k))]})]})]})}),'
    'u.jsx("p",{className:"legend-note",children:"Each hospital fits its own logistic meta-learner on its validation patients '
    '(out-of-fold). A positive coefficient raises the final risk when that model\'s score rises."})]})') + s[b:]

# ------------------------------------------------------------------ 5. Evaluation
sub('subtitle:"Held-out performance of the production ensemble and every member model."',
    'subtitle:"Held-out performance of the federated ensemble and every member model. Each test window is scored by its own hospital\'s unit."')
sub('u.jsxs("span",{className:"mono",children:["threshold ",e.production.threshold," fixed on validation"]})',
    'u.jsxs("span",{className:"mono",children:["thresholds A ",e.production.threshold_by_hospital.A," · B ",'
    'e.production.threshold_by_hospital.B," fixed on validation"]})')
sub('u.jsx(Je,{yAxisId:"l",domain:[.6,.85],tickFormatter:y=>y.toFixed(2),...Me,width:42}),'
    'u.jsx(Je,{yAxisId:"r",orientation:"right",domain:[0,.1],tickFormatter:y=>y.toFixed(2),...Me,width:42})',
    'u.jsx(Je,{yAxisId:"l",domain:[.7,.9],tickFormatter:y=>y.toFixed(2),...Me,width:42}),'
    'u.jsx(Je,{yAxisId:"r",orientation:"right",domain:[0,.15],tickFormatter:y=>y.toFixed(2),...Me,width:42})')
sub('domain:[.74,.9],tickFormatter:y=>y.toFixed(2)', 'domain:[.85,.95],tickFormatter:y=>y.toFixed(2)')
sub('domain:[.44,.6],tickFormatter:y=>y.toFixed(2)', 'domain:[.4,.52],tickFormatter:y=>y.toFixed(2)')
sub('const x=b==="Logistic Regression";', 'const x=b==="LightGBM";')
sub('ticks:[.005,.01,.02,.047,.1,.2,.3]', 'ticks:[.005,.01,.02,.05,.1,.2,.3]')
sub('u.jsx(ar,{x:e.production.threshold,stroke:"#3fdcc8",strokeDasharray:"4 3",label:{value:"0.047 selected",fill:"#3fdcc8",fontSize:10,position:"top"}})',
    'u.jsx(ar,{x:e.production.threshold_by_hospital.B,stroke:"#4e9bf0",strokeDasharray:"4 3",label:{value:`B ${e.production.threshold_by_hospital.B}`,fill:"#4e9bf0",fontSize:10,position:"insideTopRight"}}),'
    'u.jsx(ar,{x:e.production.threshold_by_hospital.A,stroke:"#3fdcc8",strokeDasharray:"4 3",label:{value:`A ${e.production.threshold_by_hospital.A}`,fill:"#3fdcc8",fontSize:10,position:"top"}})')
sub('eyebrow:"ensemble · validation split (where the threshold was chosen)"',
    'eyebrow:"ensemble · both hospitals\' validation patients (where the thresholds were chosen)"')

# ------------------------------------------------------------------ 6. Model lab + model detail
sub('e.weight>0?{key:"member",label:"Ensemble member"}:{key:"candidate",label:"Evaluated · weight 0"}',
    'e.weight>0||e.meta?{key:"member",label:"Stacking member"}:{key:"candidate",label:"Evaluated · weight 0"}')
sub('new Set(["ensemble","lightgbm","xgboost","gru","logistic_regression"])',
    'new Set(["ensemble","xgb_ensemble5","lightgbm","transformer","mb_tcn"])')
sub('subtitle:"Eight trained architectures plus the calibrated weighted ensemble, evaluated on the untouched final test split."',
    'subtitle:"Five federated neural architectures and three shared tree models, plus each hospital\'s stacking ensemble, '
    'evaluated on both hospitals\' untouched test patients."')
sub('" Trained set: Logistic Regression, Random Forest, Linear SVM, XGBoost, LightGBM, LSTM, GRU and Temporal CNN. The ensemble '
    'is the fusion model — it combines calibrated member outputs. Latency is measured on CPU for one 16-hour window."',
    '" Trained set: Multi-Branch TCN, CNN-RNN, Event-Aggregation LSTM, LSTM and Transformer (weights federated with FedProx), '
    'plus XGBoost ×5, LSTM features + LightGBM and LightGBM (trained at each hospital and shared as models). The Federated '
    'Ensemble is each hospital\'s stacking meta-learner over the calibrated members; every test window is scored by its own '
    'hospital\'s unit. Latency is measured on CPU for one 16-hour window."')
sub('n.id==="ensemble"?t.production.version:"1.0.0"', 't.production.version')
sub('u.jsx(Ki,{label:"ensemble_weight",value:n.id==="ensemble"?"—":ui(n.weight),hint:"SLSQP, validation log-loss"})',
    'u.jsx(Ki,{label:"stacking_coefficient",value:n.id==="ensemble"||!n.meta?"—":`A ${n.meta.A.toFixed(3)} · B ${n.meta.B.toFixed(3)}`,'
    'hint:"per-hospital meta-learner, on log-odds"}),n.per_hospital_test_auroc&&u.jsx(Ki,{label:"test_auroc_by_hospital",'
    'value:`A ${n.per_hospital_test_auroc.A.toFixed(3)} · B ${n.per_hospital_test_auroc.B.toFixed(3)}`,hint:"each hospital\'s own test patients"})')
sub('h.epochs_trained&&u.jsx(Ki,{label:"epochs",value:h.epochs_trained,hint:`batch ${h.batch_size} · lr ${h.learning_rate}`})',
    'h.best_round&&u.jsx(Ki,{label:"federated_round",value:`${h.best_round} of ${h.federated_rounds}`,'
    'hint:`${h.aggregation} · ${h.local_epochs} local epoch per round · batch ${h.batch_size} · lr ${h.learning_rate}`}),'
    'h.shared_as&&u.jsx(Ki,{label:"federation",value:"shared model",hint:h.shared_as})')
sub('"combines isotonic-calibrated member probabilities"', '"stacks the isotonic-calibrated members\' log-odds, per hospital"')
sub("The production ensemble's occlusion attribution (Sentinel Ensemble page) covers their contribution.",
    "The Federated Ensemble page shows the occlusion attribution of the final risk.")

# ------------------------------------------------------------------ 7. Agent Network run result
sub('children:["PhysioNet ",q.patient_id," · ICU hours ",q.window_end_hour-15,"–",q.window_end_hour]',
    'children:["Hospital ",q.hospital_id," · PhysioNet ",q.patient_id," · ICU hours ",q.window_end_hour-15,"–",q.window_end_hour]')
sub('children:b.result.alert?"≥ threshold · alert raised":"< threshold · no alert"',
    'children:`${b.result.risk_category?b.result.risk_category+" risk · ":""}${b.result.alert?"alert raised":"no alert"}`')
sub('"8 models · isotonic · weighted"', '"8 federated models · stacking"')
sub('u.jsx("span",{className:"dim",children:"validation-selected"})',
    'u.jsx("span",{className:"dim",children:b.result.hospital?`Hospital ${b.result.hospital} · High ≥ ${(b.result.threshold_high*100).toFixed(1)}%`:"validation-selected"})')
sub('eyebrow:"raw → isotonic calibrated → weighted"', 'eyebrow:"raw → isotonic calibrated → stacking on log-odds"')
sub('[...b.result.per_model].sort((q,V)=>V.weight-q.weight||V.calibrated-q.calibrated)',
    '[...b.result.per_model].sort((q,V)=>Math.abs(V.weighted)-Math.abs(q.weighted))')
sub('children:"Weight"}),u.jsx("th",{scope:"col",className:"is-right",children:"Contribution"})',
    'children:"Coefficient"}),u.jsx("th",{scope:"col",className:"is-right",children:"Log-odds"})')
sub('u.jsxs("td",{className:"is-right num mono",children:[(q.weight*100).toFixed(1),"%"]}),'
    'u.jsxs("td",{className:"is-right num mono",children:[(q.weighted*100).toFixed(2)," pts"]})',
    'u.jsx("td",{className:"is-right num mono",children:(q.weight>0?"+":"")+q.weight.toFixed(3)}),'
    'u.jsx("td",{className:"is-right num mono",children:(q.weighted>0?"+":"")+q.weighted.toFixed(2)})')
sub('u.jsx("td",{children:"Ensemble"}),u.jsx("td",{}),u.jsx("td",{}),u.jsx("td",{className:"is-right mono",children:"100%"}),'
    'u.jsxs("td",{className:"is-right num mono",children:[b.result.risk_percent.toFixed(2)," pts"]})',
    'u.jsx("td",{children:"Intercept → risk"}),u.jsx("td",{}),u.jsx("td",{}),u.jsx("td",{className:"is-right mono",'
    'children:b.result.intercept!=null?b.result.intercept.toFixed(3):""}),'
    'u.jsxs("td",{className:"is-right num mono",children:[b.result.risk_percent.toFixed(2),"%"]})')

# sidebar "Production model" block
sub('u.jsxs("span",{className:"mono dim",children:["v",(n==null?void 0:n.version)??"—"]})',
    'u.jsx("span",{className:"mono dim",children:(n==null?void 0:n.version)??"—"})')
sub('u.jsx("span",{children:"threshold"}),u.jsx("strong",{children:(n==null?void 0:n.threshold)??"—"})',
    'u.jsx("span",{children:"threshold"}),u.jsx("strong",{children:n&&n.threshold_by_hospital?`${n.threshold_by_hospital.A.toFixed(3)} / ${n.threshold_by_hospital.B.toFixed(3)}`:(n==null?void 0:n.threshold)??"—"})')
sub('n?Object.values(n.weights).filter(i=>i>0).length:"—","/8"', 'n?Object.keys(n.weights).length:"—","/8"')

# per-hospital thresholds on the model detail page
TH = '(l.threshold_by_hospital?`A ${l.threshold_by_hospital.A} · B ${l.threshold_by_hospital.B}`:l.threshold)'
sub('eyebrow:`threshold ${l.threshold} · final test`', 'eyebrow:`threshold ${' + TH + '} · final test`')
sub('`threshold ${l.threshold}`', '`threshold ${' + TH + '}`')

# login page
sub('"Agent 2 · Sepsis prediction (eight-model calibrated ensemble)"', '"Agent 2 · Sepsis prediction (8 federated models · stacking ensemble)"')
sub('"Agent 3 · Explainability & clinical guidance"]})]})',
    '"Agent 3 · Explainability & clinical guidance"]}),u.jsxs("li",{children:[u.jsx("span",{className:"mono",children:"FL"}),'
    '"Federated learning · every hospital unit trains on its own patients"]})]})')
sub("A three-agent pipeline turns ICU observations into a calibrated risk estimate,",
    "Inside each hospital's federated unit, a three-agent pipeline turns ICU observations into a calibrated risk estimate,")

# ------------------------------------------------------------------ 8. Federated Learning page
FED_PAGE = r'''
const FED__=__FEDJSON__;
function FedPage__(){const F=FED__,[sel,setSel]=E.useState(F.architectures.find(a=>a.id==="transformer")?"transformer":F.architectures[0].id),
pct=v=>v==null?"—":`${(v*100).toFixed(1)}%`,fmt=(v,f)=>v==null?"—":f==="pct"?pct(v):Number(v).toFixed(3),
cmp=k=>F.comparison.find(c=>c.metric.startsWith(k)),au=cmp("AUROC"),acc=cmp("Accuracy"),fl=cmp("Sepsis patients"),fa=cmp("Non-sepsis"),
rd=E.useMemo(()=>Array.from({length:F.rounds},(_,i)=>{const o={round:i+1};F.architectures.forEach(a=>{const x=a.rounds.find(z=>z.round===i+1);o[a.id]=x?+x.weighted.toFixed(4):null});return o}),[]),
A=F.architectures.find(a=>a.id===sel),
flow=[["01","Hospital units",`Each hospital trains every architecture on its own patients · ${F.local_epochs} local epoch per round`],
["02","Security layer","Every update is signed with the hospital's HMAC-SHA256 key; unsigned or altered updates are dropped"],
["03","Orchestrator agent","Validates and filters updates: finite values, plausible count, update size, direction"],
["04","Federated aggregation",`${F.aggregation} (μ ${F.mu}), weighted by each hospital's training windows`],
["05","Global model","Validated on both hospitals; the best round per architecture is kept"],
["06","Universal update","Global weights go back to every hospital for the next round"]];
return u.jsxs("div",{className:"page page--lab",children:[
u.jsx(zt,{variant:"lab",eyebrow:"federated learning unit",title:"Federated Learning",subtitle:"Each hospital runs its own unit on its own patients. Only signed model updates leave the hospital; patient rows never do.",
meta:u.jsxs(u.Fragment,{children:[u.jsxs("span",{className:"mono",children:["aggregation: ",F.aggregation," · μ ",F.mu]}),u.jsxs("span",{className:"mono",children:[F.hospitals.length," hospitals · ",F.rounds," rounds · ",F.architectures.length," federated architectures"]}),u.jsxs("span",{className:"mono",children:["version ",F.version]})]})}),
u.jsxs("div",{className:"lab-metrics",children:[
u.jsx(Hi,{icon:Rk,label:"hospital_units",value:`${F.hospitals.length}`,note:F.hospitals.map(h=>`${h.id}: ${h.train.patients.toLocaleString()} training patients`).join(" · "),accent:!0}),
u.jsx(Hi,{icon:dO,label:"rounds",value:F.rounds,decimals:0,note:`per architecture · ${F.local_epochs} local epoch per round · best round deployed`}),
u.jsx(Hi,{icon:Ek,label:"updates_accepted",value:`${F.updates_accepted}/${F.updates_total}`,note:"orchestrator agent · after the security layer"}),
u.jsx(Hi,{icon:EL,label:"patient_rows_shared",value:F.preprocessing.patient_rows_shared,decimals:0,note:`${F.preprocessing.numbers_shared_per_hospital.toLocaleString()} aggregate numbers per hospital for preprocessing`}),
u.jsx(Hi,{icon:Nh,label:"auroc",value:au.fed,note:`centralised ${au.cen.toFixed(3)} on the same patients`}),
u.jsx(Hi,{icon:hA,label:"accuracy",value:pct(acc.fed),note:`centralised ${pct(acc.cen)} · ${F.test_windows.toLocaleString()} test windows`}),
u.jsx(Hi,{icon:bL,label:"flagged_early",value:pct(fl.fed),note:`${fl.fed_n} sepsis patients before onset`}),
u.jsx(Hi,{icon:ML,label:"false_alert_patients",value:pct(fa.fed),note:`${fa.fed_n} patients without sepsis`})]}),
u.jsx(pe,{title:"One training round",eyebrow:"the process every round follows, for every architecture",children:u.jsx("ol",{className:"fed-flow",children:flow.map(([n,t,d])=>u.jsxs("li",{children:[u.jsx("span",{className:"fed-flow__n mono",children:n}),u.jsx("strong",{children:t}),u.jsx("span",{className:"dim",children:d})]},n))})}),
u.jsx("div",{className:"grid grid--md",children:F.hospitals.map(h=>u.jsx(pe,{title:h.name,eyebrow:`hospital unit ${h.id} · personalised on its own validation patients`,children:u.jsxs("div",{className:"md-facts",children:[
u.jsx(Ki,{label:"training",value:h.train.patients.toLocaleString(),hint:`patients · ${h.train.windows.toLocaleString()} windows · ${pct(h.train.positive_rate)} positive`}),
u.jsx(Ki,{label:"validation",value:h.validation.patients.toLocaleString(),hint:`patients · ${h.validation.windows.toLocaleString()} windows`}),
u.jsx(Ki,{label:"test",value:h.test.patients.toLocaleString(),hint:`patients · ${h.test.windows.toLocaleString()} windows`}),
u.jsx(Ki,{label:"alert_threshold",value:h.threshold.toFixed(4),hint:`High risk from ${h.threshold_high.toFixed(4)} · best F1 with recall ≥ 0.50`}),
u.jsx(Ki,{label:"test_auroc",value:h.test_metrics.auroc.toFixed(3),hint:`centralised ${h.centralised.auroc.toFixed(3)}`}),
u.jsx(Ki,{label:"accuracy",value:pct(h.test_metrics.accuracy),hint:`sensitivity ${pct(h.test_metrics.sensitivity)} · specificity ${pct(h.test_metrics.specificity)}`}),
u.jsx(Ki,{label:"flagged_early",value:pct(h.test_metrics.flagged_early),hint:`${h.test_metrics.flagged} sepsis patients · median ${h.test_metrics.median_lead_h} h ahead`}),
u.jsx(Ki,{label:"false_alert_patients",value:pct(h.test_metrics.false_alert),hint:`${h.test_metrics.false_alerts} without sepsis`})]})},h.id))}),
u.jsxs("div",{className:"grid grid--lab-top",children:[
u.jsxs(pe,{title:"Global model by round",eyebrow:"validation AUROC, both hospitals (window-weighted)",children:[u.jsx(Dt,{width:"100%",height:300,children:u.jsxs(lu,{data:rd,margin:{top:8,right:16,left:-6,bottom:12},children:[
u.jsx(Ot,{...Lt}),u.jsx(it,{dataKey:"round",type:"number",domain:[1,F.rounds],ticks:rd.map(r=>r.round),tickFormatter:x=>`R${x}`,...Me}),
u.jsx(Je,{domain:[.75,.85],tickFormatter:x=>x.toFixed(2),...Me,width:44}),
u.jsx(Xe,{content:u.jsx(Xt,{labelFormatter:x=>`Round ${x}`,formatter:x=>Number(x).toFixed(4)})}),u.jsx(Or,{wrapperStyle:{fontSize:11,color:"#8b97a3"}}),
...F.architectures.map(a=>u.jsx(hn,{type:"monotone",dataKey:a.id,name:a.name,stroke:vi(a.id),strokeWidth:a.id===sel?2.8:1.6,dot:{r:3,fill:vi(a.id)},animationDuration:700},a.id))]})}),
u.jsx("p",{className:"legend-note",children:"Each architecture is federated on its own. The round with the best validation AUROC is deployed; test patients are never used to choose it."})]}),
u.jsxs(pe,{title:"What crosses the hospital boundary",eyebrow:"shared · never shared",children:[u.jsx("ul",{className:"fed-list",children:F.shared.map(x=>u.jsxs("li",{children:[u.jsx("span",{className:"fed-list__tag fed-list__tag--ok mono",children:"shared"}),x]},x))}),
u.jsx("ul",{className:"fed-list",children:F.never_shared.map(x=>u.jsxs("li",{children:[u.jsx("span",{className:"fed-list__tag fed-list__tag--no mono",children:"never"}),x]},x))}),
u.jsxs("p",{className:"legend-note",children:["Shared tree models: ",F.shared_models.map(m=>m.name).join(", "),". Gradient-boosted trees cannot be averaged weight by weight, so each hospital trains its own copy and the copies are averaged by training windows."]})]})]}),
u.jsxs(pe,{title:"Orchestrator agent decisions",eyebrow:"every hospital update, every round · rules applied after the security layer",actions:u.jsx("div",{className:"segmented segmented--lab fed-seg",role:"tablist","aria-label":"Architecture",children:F.architectures.map(a=>u.jsx("button",{type:"button",role:"tab","aria-selected":sel===a.id,className:sel===a.id?"is-active":"",onClick:()=>setSel(a.id),children:a.name},a.id))}),children:[
u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[u.jsx("thead",{children:u.jsxs("tr",{children:[u.jsx("th",{scope:"col",children:"Round"}),...F.hospitals.map(h=>u.jsx("th",{scope:"col",children:`Hospital ${h.id}`},h.id)),u.jsx("th",{scope:"col",className:"is-right",children:"Update size A · B"}),u.jsx("th",{scope:"col",className:"is-right",children:"Cosine"}),u.jsx("th",{scope:"col",className:"is-right",children:"Val AUROC A · B"}),u.jsx("th",{scope:"col",children:"Global model"})]})}),
u.jsx("tbody",{children:A.rounds.map(r=>u.jsxs("tr",{className:r.round===A.best_round?"row-production":"",children:[u.jsxs("td",{className:"mono",children:[r.round,r.round===A.best_round?" · deployed":""]}),
...F.hospitals.map(h=>{const c=r.clients.find(z=>z.client===h.id);return u.jsx("td",{children:u.jsx(Ke,{tone:c&&c.status==="accepted"?"success":"critical",size:"sm",children:c?c.status+(c.reasons.length?` · ${c.reasons.join(", ")}`:""):"—"})},h.id)}),
u.jsx("td",{className:"is-right num mono",children:r.clients.map(c=>c.norm==null?"—":c.norm.toFixed(2)).join(" · ")}),
u.jsx("td",{className:"is-right num mono",children:r.clients[0]&&r.clients[0].cosine!=null?r.clients[0].cosine.toFixed(3):"—"}),
u.jsx("td",{className:"is-right num mono",children:`${r.A.toFixed(3)} · ${r.B.toFixed(3)}`}),
u.jsx("td",{className:"mono muted",children:`sha ${r.digest}`})]},r.round))})]})}),
u.jsx("ul",{className:"fed-rules",children:F.rules.map(x=>u.jsx("li",{children:x},x))}),
u.jsxs("p",{className:"legend-note",children:[F.security,". ",A.name,": ",(A.parameters_bytes/1e3).toFixed(0)," kB of weights each way per hospital per round."]})]}),
u.jsxs("div",{className:"grid grid--lab-top",children:[
u.jsxs(pe,{title:"Federated vs centralised",eyebrow:`same patients · ${F.test_windows.toLocaleString()} test windows from both hospitals`,children:[u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[
u.jsx("thead",{children:u.jsxs("tr",{children:[u.jsx("th",{scope:"col",children:"Metric"}),u.jsx("th",{scope:"col",className:"is-right",children:"Federated (FedProx)"}),u.jsx("th",{scope:"col",className:"is-right",children:"Centralised (data pooled)"}),u.jsx("th",{scope:"col",className:"is-right",children:"Phase-I ensemble"})]})}),
u.jsx("tbody",{children:F.comparison.map(c=>u.jsxs("tr",{children:[u.jsx("td",{children:c.metric}),u.jsxs("td",{className:"is-right num mono",children:[fmt(c.fed,c.fmt),c.fed_n?u.jsxs("span",{className:"dim",children:[" (",c.fed_n,")"]}):null]}),u.jsxs("td",{className:"is-right num mono",children:[fmt(c.cen,c.fmt),c.cen_n?u.jsxs("span",{className:"dim",children:[" (",c.cen_n,")"]}):null]}),u.jsx("td",{className:"is-right num mono muted",children:fmt(c.p1,c.fmt)})]},c.metric))})]})}),
u.jsxs("p",{className:"legend-note",children:["Centralised trains the same models on both hospitals' training patients pooled in one place — the upper bound federated learning tries to reach without moving data. ",F.phase1_note,"."]})]}),
u.jsxs(pe,{title:"Best round per architecture",eyebrow:"validation AUROC of the deployed global model",children:[u.jsx(Dt,{width:"100%",height:250,children:u.jsxs(ia,{data:F.architectures.map(a=>({id:a.id,name:a.name,auroc:+a.best_auroc.toFixed(4)})),layout:"vertical",margin:{top:4,right:56,left:8,bottom:0},children:[
u.jsx(Ot,{...Lt,horizontal:!1}),u.jsx(it,{type:"number",domain:[.75,.85],tickFormatter:x=>x.toFixed(2),...Me}),u.jsx(Je,{type:"category",dataKey:"name",width:150,...Me}),
u.jsx(Xe,{cursor:{fill:"rgba(255,255,255,0.03)"},content:u.jsx(Xt,{formatter:x=>Number(x).toFixed(4)})}),
u.jsxs(tn,{dataKey:"auroc",name:"Validation AUROC",radius:[0,3,3,0],animationDuration:700,children:[F.architectures.map(a=>u.jsx(la,{fill:vi(a.id),fillOpacity:.8},a.id)),u.jsx(Hn,{dataKey:"auroc",position:"right",formatter:x=>x.toFixed(3),className:"bar-label"})]})]})}),
u.jsx("p",{className:"legend-note",children:"The shared tree models and each hospital's stacking meta-learner are trained after the federated rounds, on top of these global networks."})]})]})]})}
'''.strip().replace("__FEDJSON__", J(fed))
a = s.index("function jle(")
s = s[:a] + FED_PAGE + s[a:]
sub('u.jsx(Le,{path:"models/:modelId",element:u.jsx(yle,{})}),',
    'u.jsx(Le,{path:"models/:modelId",element:u.jsx(yle,{})}),u.jsx(Le,{path:"federated",element:u.jsx(FedPage__,{})}),')
sub('{to:"/ml/models",label:"Models",icon:Rk},', '{to:"/ml/models",label:"Models",icon:Rk},{to:"/ml/federated",label:"Federated Learning",icon:Ek},')
sub('[/^\\/ml\\/models$/,"Model Lab"],', '[/^\\/ml\\/models$/,"Model Lab"],[/^\\/ml\\/federated$/,"Federated Learning"],')

# leftovers that would point at the Phase-I models
for word in ("logistic_regression", "temporal_cnn", "random_forest", "SLSQP weights", "Sentinel Ensemble"):
    if word in s:
        sys.exit(f"left over: {word}")
for word in ("0.047 selected", "threshold 0.047", ".02,.047,", "threshold:.047"):
    if word in s:
        sys.exit(f"left over: {word}")
open(JS, "w", encoding="utf-8").write(s)

css = open(CSS, encoding="utf-8").read()
if ".fed-flow" not in css:
    css += (
        ".fed-flow{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:1px;"
        "background:#1a2533;border:1px solid #1a2533;border-radius:4px;overflow:hidden}"
        ".fed-flow li{background:#0c1118f7;padding:12px 22px 14px 14px;display:flex;flex-direction:column;gap:5px;position:relative;min-width:0}"
        ".fed-flow li strong{color:var(--text-0);font-size:var(--fs-md);font-weight:600}"
        ".fed-flow li .dim{font-size:var(--fs-xs);line-height:1.45;color:var(--text-2)}"
        ".fed-flow__n{color:var(--teal-strong);font-size:var(--fs-2xs);letter-spacing:.06em}"
        ".fed-flow li:not(:last-child):after{content:\"→\";position:absolute;right:7px;top:11px;color:var(--teal);font-size:13px}"
        ".fed-list{list-style:none;margin:0 0 12px;padding:0;display:flex;flex-direction:column;gap:7px;font-size:var(--fs-sm);color:var(--text-1)}"
        ".fed-list li{display:flex;gap:10px;align-items:baseline}"
        ".fed-list__tag{flex:0 0 52px;font-size:var(--fs-2xs);text-transform:uppercase;letter-spacing:.06em}"
        ".fed-list__tag--ok{color:var(--teal-strong)}.fed-list__tag--no{color:var(--red-strong)}"
        ".fed-rules{margin:12px 0 0;padding-left:18px;font-size:var(--fs-xs);color:var(--text-2);display:flex;flex-direction:column;gap:3px}"
        "@media (max-width:1180px){.fed-flow{grid-template-columns:repeat(3,minmax(0,1fr))}}"
        ".fed-seg{flex-wrap:wrap;max-width:100%}.panel__head:has(.fed-seg){flex-wrap:wrap;gap:10px}.panel__actions:has(.fed-seg){min-width:0;max-width:100%}"
        "@media (max-width:640px){.fed-flow{grid-template-columns:minmax(0,1fr)}.fed-flow li:not(:last-child):after{content:\"↓\";top:auto;bottom:4px}}")
    open(CSS, "w", encoding="utf-8").write(css)
print("patched", JS)

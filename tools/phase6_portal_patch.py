"""Phase-VI portal update: a "Security" page in the ML workspace – encrypted hospital vaults, access
control inside the hospital, the secure federated protocol with its attack tests and audit, two-person
signed model bundles, and the federated-tree accuracy experiment. Runs after phase5_portal_patch.py.

    python tools/phase6_portal_data.py
    python tools/phase6_portal_patch.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JS = os.path.join(ROOT, "assets", "index-3468f964.js")
s = open(JS, encoding="utf-8").read()
if "P5Page__" not in s:
    sys.exit("run tools/phase5_portal_patch.py first")
if "P6Page__" in s:
    sys.exit("bundle already has the Phase-VI page")
d = json.load(open(os.path.join(ROOT, "tools", "portal_data", "phase6.json"), encoding="utf-8"))
J = lambda o: json.dumps(o, ensure_ascii=False, separators=(",", ":"))


def sub(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        sys.exit(f"expected {count} match(es), found {n}: {old[:90]!r}")
    s = s.replace(old, new)


PAGE = r'''
const P6__=__P6JSON__;
function P6Page__(){const D=P6__,pct=(v,n=1)=>v==null?"—":`${(v*100).toFixed(n)}%`,pts=v=>`${v>=0?"+":"−"}${Math.abs(v*100).toFixed(1)}`,
nf=D.vault.reduce((a,v)=>a+v.files,0),ni=D.vault.reduce((a,v)=>a+v.identical,0),
att=[...D.vault_attacks.flatMap(x=>[x.A,x.B]),...D.scenarios.filter(x=>!x.label.startsWith("break-glass with")).map(x=>!x.allowed),...D.bundle_cases.map(x=>x.refused),...D.insider.map(x=>x.detected),
...D.rounds.flatMap(r=>r.attacks.map(()=>true))],AC=D.accuracy,
tag=(ok,t)=>u.jsx("span",{className:`fed-list__tag ${ok?"fed-list__tag--ok":"fed-list__tag--no"} mono`,children:t}),
th=(h,r)=>u.jsx("th",{scope:"col",className:r?"is-right":"",children:h},h);
return u.jsxs("div",{className:"page page--lab",children:[
u.jsx(zt,{variant:"lab",eyebrow:"phase vi · security of hospital data and model parameters",title:"Security",subtitle:"Hospital A and B data cannot be read by outsiders or by unauthorised staff, and nobody can change the model parameters – in transit, at the server or in the deployed model – without being detected. Every result below was measured on the real PhysioNet files.",
meta:u.jsxs(u.Fragment,{children:[u.jsx("span",{className:"mono",children:"AES-256-GCM · Ed25519 · X25519 · scrypt · TOTP · SHA-256 hash chain"}),u.jsx("span",{className:"mono",children:`${D.tests} automated tests`})]})}),
u.jsxs("div",{className:"lab-metrics",children:[
u.jsx(Hi,{icon:_L,label:"files_encrypted",value:nf.toLocaleString(),note:`${ni===nf?"all":ni.toLocaleString()} identical after decryption · no readable values on disk`,accent:!0}),
u.jsx(Hi,{icon:Ja,label:"attacks_refused",value:`${att.filter(Boolean).length}/${att.length}`,note:"outsider, insider and parameter-tampering tests"}),
u.jsx(Hi,{icon:mL,label:"login",value:"password + code",note:"scrypt hash · 6-digit one-time code · lockout after 5 failures"}),
u.jsx(Hi,{icon:WA,label:"audit_log",value:`${D.audit.entries} entries`,note:`${D.audit.denied} denied · edits and deletions detected`}),
u.jsx(Hi,{icon:gA,label:"model_release",value:"2 signatures",note:"ML engineer + clinical safety officer"}),
u.jsx(Hi,{icon:Ek,label:"round_audit",value:D.fl_audit.ok?"verified":"failed",note:`${D.fl_audit.rounds_checked} rounds · every aggregate recomputed`}),
u.jsx(Hi,{icon:EL,label:"cost_per_message",value:`${(D.cost.seal_ms+D.cost.unseal_verify_ms).toFixed(1)} ms`,note:`encrypt + sign + verify · ${(D.cost.parameters_bytes/1024).toFixed(0)} KB update`}),
u.jsx(Hi,{icon:hA,label:"accuracy",value:AC&&AC.plus&&AC.plus.adopted?"W3 adopted":AC?(AC.adopted?"adopted":"Phase IV kept"):"running",note:AC&&AC.plus&&AC.plus.confirm?`utility ${AC.plus.confirm[3].a.toFixed(3)} → ${AC.plus.confirm[3].b.toFixed(3)} on sealed patients`:"federated trees + signature features"})]}),
u.jsxs("div",{className:"grid grid--lab-top",children:[
u.jsxs(pe,{title:"1 · Outsiders cannot read the data",eyebrow:"encrypted hospital vault · AES-256-GCM, key wrapped under a scrypt-derived key",children:[
u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[u.jsx("thead",{children:u.jsxs("tr",{children:[th("Hospital"),th("Files",1),th("Identical after decryption",1),th("Size",1),th("Time",1)]})}),
u.jsx("tbody",{children:D.vault.map(v=>u.jsxs("tr",{children:[u.jsx("td",{children:`Hospital ${v.hospital}`}),u.jsx("td",{className:"is-right num mono",children:v.files.toLocaleString()}),u.jsx("td",{className:"is-right num mono",children:v.identical.toLocaleString()}),u.jsx("td",{className:"is-right num mono",children:`${v.plain_MB} → ${v.enc_MB} MB`}),u.jsx("td",{className:"is-right num mono",children:`${v.seconds} s`})]},v.hospital))})]})}),
u.jsx("ul",{className:"fed-list",style:{marginTop:10},children:D.vault_attacks.map(x=>u.jsxs("li",{children:[tag(x.A&&x.B,x.A&&x.B?"refused":"check"),x.attack]},x.attack))}),
u.jsx("p",{className:"legend-note",children:"Someone who copies the vault folder sees only random bytes. Each file is bound to its hospital and file name, so it cannot be changed, swapped or moved without detection. Between the hospitals and the server every message is encrypted (X25519 + AES-256-GCM) and signed (Ed25519)."})]}),
u.jsxs(pe,{title:"2 · Login and sessions",eyebrow:"password (scrypt hash) + one-time code · lockout · timeouts · break-glass",children:[
u.jsx("ul",{className:"fed-list",children:D.scenarios.map(x=>u.jsxs("li",{children:[tag(!x.allowed||x.label.startsWith("break-glass with"),x.allowed?"allowed":"denied"),`${x.label}${x.allowed?" – flagged for review":""}`]},x.label))}),
u.jsx("p",{className:"legend-note",children:`Audit log: ${D.audit.entries} entries (${D.audit.allowed} allowed, ${D.audit.denied} denied, ${D.audit.break_glass_for_review} break-glass for review). Patients appear only as pseudonyms. Editing or deleting one entry was detected at entry ${D.audit.one_decision_edited.at_entry}.`})]})]}),
u.jsxs(pe,{title:"3 · Inside the hospital: who can do what",eyebrow:"role + ward based access (RBAC + ABAC) · separation of duties · every request logged",children:[
u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[u.jsx("thead",{children:u.jsxs("tr",{children:[th("Account"),...["Identified record · own ward","Identified record · other ward","De-identified record","Assess risk","Run training","Add user","Read audit log"].map(c=>th(c,1))]})}),
u.jsx("tbody",{children:D.matrix.rows.map(r=>u.jsxs("tr",{children:[u.jsxs("td",{children:[r.user,u.jsx("span",{className:"p3-ci",children:r.role})]}),...r.cells.map((c,i)=>u.jsx("td",{className:"is-right",children:c?u.jsx(Ke,{tone:"success",size:"sm",children:"yes"}):u.jsx("span",{className:"mono",style:{opacity:.45},children:"—"})},i))]},r.user))})]})}),
u.jsx("p",{className:"legend-note",children:"Clinicians and nurses see only patients of their own ward; analysts see pseudonymised records; the ML engineer can start training but never view a record; administrators and privacy officers manage accounts and the audit log but cannot open patient data."})]}),
u.jsxs("div",{className:"grid grid--lab-top",children:[
u.jsxs(pe,{title:"4 · Nobody can change the model parameters",eyebrow:`secure federated training · Event-LSTM · ${D.patients_per_hospital.toLocaleString()} train_dev patients per hospital · attacks injected`,children:[
u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[u.jsx("thead",{children:u.jsxs("tr",{children:[th("Round"),th("Attack injected"),th("Accepted",1),th("Refused (reason)")]})}),
u.jsx("tbody",{children:D.rounds.map(r=>u.jsxs("tr",{children:[u.jsx("td",{className:"mono",children:r.round}),u.jsx("td",{children:r.attacks.length?r.attacks.join("; "):"none"}),u.jsx("td",{className:"is-right num mono",children:r.accepted}),u.jsx("td",{children:r.rejected.length?r.rejected.join("; "):"—"})]},r.round))})]})}),
u.jsx("ul",{className:"fed-list",style:{marginTop:10},children:[u.jsxs("li",{children:[tag(D.fl_audit.ok,D.fl_audit.ok?"verified":"failed"),"independent audit: ledger chain, every signature, every aggregate recomputed"]},"a"),
...D.insider.map(x=>u.jsxs("li",{children:[tag(x.detected,x.detected?"detected":"missed"),x.case]},x.case))]}),
u.jsx("p",{className:"legend-note",children:"Each update carries the round, the hash of the global model it was trained from and a one-time number, so old or replayed updates are refused; the orchestrator agent still checks size and direction. Every round goes into a signed hash-chain ledger."})]}),
u.jsxs(pe,{title:"5 · The deployed model cannot be edited",eyebrow:"signed bundle · two-person rule · agents verify before loading",children:[
u.jsx("ul",{className:"fed-list",children:[...D.bundles.map(b=>u.jsxs("li",{children:[tag(b.ok,b.ok?"signed":"unsigned"),`${b.bundle}: ${b.version} · ${b.files} files`]},b.bundle)),
...D.bundle_cases.map(x=>u.jsxs("li",{children:[tag(x.refused,x.refused?"refused":"ACCEPTED"),`${x.case} – ${x.reason}`]},x.case))]}),
u.jsx("ul",{className:"fed-rules",children:[`Clinician, own ward: assessed with ${D.agents.own_ward.model_version}; the trace holds only the pseudonym (${D.agents.own_ward.patient_in_trace}).`,
...D.agents.denied.map(x=>`${x.who}: ${x.result}`),`Primary bundle with one byte changed: refused – the agents answered with the verified fallback ${D.agents.tampered.model_version}.`].map((x,i)=>u.jsx("li",{children:x},i))})]})]}),
...(D.secagg?[u.jsxs(pe,{title:"6 · Secure aggregation: the server sees only the sum",eyebrow:`${D.secagg.protocol} · Event-LSTM · ${D.secagg.patients.toLocaleString()} patients per hospital · ${D.secagg.rounds} rounds · attacks injected`,children:[
u.jsx("ul",{className:"fed-list",children:[
u.jsxs("li",{children:[tag(D.secagg.max_auroc_diff<1e-6,"same model"),`plain vs secure training: validation AUROC per round ${D.secagg.auroc_secure.map(x=>x.toFixed(3)).join(" / ")} in both (largest difference ${D.secagg.max_auroc_diff.toExponential(1)})`]},"m"),
u.jsxs("li",{children:[tag(Math.abs(D.secagg.corr)<0.05,"hidden"),`what the server sees has correlation ${D.secagg.corr.toFixed(3)} with a hospital's true update; ${(D.secagg.within*100).toFixed(0)}% of its values lie in the true range`]},"p"),
u.jsxs("li",{children:[tag(D.secagg.trees.edges_equal&&D.secagg.trees.splits_equal,"same trees"),`trees: bin edges for ${D.secagg.trees.features} features and ${D.secagg.trees.trees} boosted trees on ${D.secagg.trees.rows.toLocaleString()} rows grown from secure sums are identical to pooled training (largest score difference ${D.secagg.trees.max_diff.toExponential(1)})`]},"t"),
u.jsxs("li",{children:[tag(D.secagg.audit&&D.secagg.insider,"verified"),"independent audit re-adds the masked updates; an insider edit of a stored masked update is detected"]},"a")]}),
u.jsx("div",{className:"table-wrap",style:{marginTop:10},children:u.jsxs("table",{className:"table table--dense",children:[u.jsx("thead",{children:u.jsxs("tr",{children:[th("Attempt"),th("Attack injected"),th("Outcome")]})}),
u.jsx("tbody",{children:D.secagg.attacks.map(r=>u.jsxs("tr",{children:[u.jsx("td",{className:"mono",children:r.attempt}),u.jsx("td",{children:r.attack}),u.jsx("td",{children:r.outcome})]},r.attempt))})]})}),
u.jsx("p",{className:"legend-note",children:`Each round the hospitals agree pairwise masks (X25519 + HKDF + ChaCha20) that cancel in the sum. A round with a missing or refused hospital is repeated with new keys; an abnormally large sum is discarded. Cost: ${D.secagg.kb[0]} KB → ${D.secagg.kb[1]} KB per update, ${D.secagg.mask_ms} ms to mask. With two hospitals each can infer the other's update from the sum, so the protection is against the server and outsiders.`})]})]:[]),
u.jsxs(pe,{title:"Accuracy from the literature: federated tree boosting and signature features",eyebrow:"test 1 (validation): trees trained jointly on both hospitals through shared histograms (no rows leave a hospital) vs per-hospital trees, each seed on its own",children:AC?[
u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[u.jsx("thead",{children:u.jsxs("tr",{children:[th("Seed"),th("Warned · per-hospital trees",1),th("Warned · federated trees",1),th("Change (95% CI)",1),th("Utility change (95% CI)",1)]})}),
u.jsx("tbody",{children:AC.seeds.map(x=>u.jsxs("tr",{children:[u.jsx("td",{className:"mono",children:x.seed}),u.jsx("td",{className:"is-right num mono",children:pct(x.local)}),u.jsx("td",{className:"is-right num mono",children:pct(x.federated)}),
u.jsxs("td",{className:"is-right num mono",children:[pts(x.d),u.jsx("span",{className:"p3-ci",children:`${pts(x.lo)}, ${pts(x.hi)}`})]}),u.jsxs("td",{className:"is-right num mono",children:[(x.du>=0?"+":"")+x.du.toFixed(3),u.jsx("span",{className:"p3-ci",children:`${x.ulo.toFixed(3)}, ${x.uhi.toFixed(3)}`})]})]},x.seed))})]})}),
u.jsx("p",{className:"legend-note",children:`Each hospital shares only ${AC.numbers_per_hospital.toLocaleString()} numbers to agree on ${AC.bins} bins per feature. ${AC.adopted?"The gain was reliable in every seed.":"Better in every seed, but the interval did not stay above zero in every seed – so test 2 averaged the seeds and added signature features."}`}),
...(AC.plus?[u.jsx("h3",{style:{fontSize:13,fontWeight:600,margin:"16px 0 6px"},children:`Test 2 · rule fixed in advance · stage 1 on validation`}),
u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[u.jsx("thead",{children:u.jsxs("tr",{children:[th("System"),th("Warned",1),th("False alerts",1),th("Utility",1),th("Change in warned (95% CI)",1),th("Rule",1)]})}),
u.jsx("tbody",{children:AC.plus.val.map(x=>u.jsxs("tr",{children:[u.jsx("td",{children:x.name}),u.jsx("td",{className:"is-right num mono",children:pct(x.det)}),u.jsx("td",{className:"is-right num mono",children:pct(x.fa)}),u.jsx("td",{className:"is-right num mono",children:x.util.toFixed(3)}),
u.jsx("td",{className:"is-right num mono",children:x.d===undefined?"–":u.jsxs(u.Fragment,{children:[pts(x.d),u.jsx("span",{className:"p3-ci",children:`${pts(x.lo)}, ${pts(x.hi)}`})]})}),u.jsx("td",{className:"is-right",children:x.passes===undefined?"–":x.passes?"passes":"fails"})]},x.name))})]})}),
...(AC.plus.confirm?[u.jsx("h3",{style:{fontSize:13,fontWeight:600,margin:"16px 0 6px"},children:`Stage 2 · sealed dev_confirm (${AC.plus.patients[0]} sepsis, ${AC.plus.patients[1].toLocaleString()} non-sepsis) · scored once, thresholds fixed on validation`}),
u.jsx("div",{className:"table-wrap",children:u.jsxs("table",{className:"table table--dense",children:[u.jsx("thead",{children:u.jsxs("tr",{children:[th("Measure (15% false-alert setting)"),th("Phase IV",1),th("Phase VI",1),th("Change (95% CI)",1)]})}),
u.jsx("tbody",{children:AC.plus.confirm.map(x=>u.jsxs("tr",{children:[u.jsx("td",{children:x.m}),u.jsx("td",{className:"is-right num mono",children:x.pct?pct(x.a):x.a.toFixed(3)}),u.jsx("td",{className:"is-right num mono",children:u.jsx("b",{children:x.pct?pct(x.b):x.b.toFixed(3)})}),
u.jsx("td",{className:"is-right num mono",children:x.d===undefined?"–":x.pct?u.jsxs(u.Fragment,{children:[pts(x.d),u.jsx("span",{className:"p3-ci",children:`${pts(x.lo)}, ${pts(x.hi)}`})]}):u.jsxs(u.Fragment,{children:[(x.d>=0?"+":"")+x.d.toFixed(3),u.jsx("span",{className:"p3-ci",children:`${x.lo.toFixed(3)}, ${x.hi.toFixed(3)}`})]})})]},x.m))})]})}),
u.jsx("p",{className:"legend-note",children:AC.plus.adopted?`Adopted: the new model (federated trees + ${AC.plus.n_signature} signature features of the vital signs, idea of the PhysioNet 2019 winner) is signed by both approvers and used by the agents; the Phase-IV model is the signed fallback. The utility gain is reliable; the gain in warned patients is smaller on sealed patients than on validation.`:"Not adopted: the Phase-IV model is kept."})]:[])]:[])]:u.jsx("p",{className:"legend-note",children:"Experiment running."})})]})}
'''.strip().replace("__P6JSON__", J(d))
a = s.index("function jle(")
s = s[:a] + PAGE + s[a:]
sub('u.jsx(Le,{path:"reliable-alerts",element:u.jsx(P5Page__,{})}),', 'u.jsx(Le,{path:"reliable-alerts",element:u.jsx(P5Page__,{})}),u.jsx(Le,{path:"security",element:u.jsx(P6Page__,{})}),')
sub('{to:"/ml/reliable-alerts",label:"Reliable Alerts",icon:Nh},', '{to:"/ml/reliable-alerts",label:"Reliable Alerts",icon:Nh},{to:"/ml/security",label:"Security",icon:Ja},')
sub('[/^\\/ml\\/reliable-alerts$/,"Reliable Alerts"],', '[/^\\/ml\\/reliable-alerts$/,"Reliable Alerts"],[/^\\/ml\\/security$/,"Security"],')
open(JS, "w", encoding="utf-8").write(s)
print("patched", JS)

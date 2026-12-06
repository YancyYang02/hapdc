
"""Release smoke test: the two reported merge defects, run against the installed wheel."""
import csv, json, sys, tempfile, hashlib, pathlib
import fixture071 as F
from hapdc import cli, lrd as LR

def run(argv):
    try:
        return cli.main([str(x) for x in argv])
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 1
    finally:
        cli._MS_CTX.clear()

def rows(p):
    p=str(p)
    if not p.endswith(".tsv"): p+=".anchors.tsv"
    return list(csv.DictReader(open(p), delimiter="\t"))

def loose(tmp):
    A=F.analysis(); t,sj=F.copy_shard(A["ms"]["all"], tmp/"loose")
    s=json.loads(sj.read_text()); R=rows(t)
    thr=min(sorted(float(r["P"]) for r in R)[-1]*1.0001, 0.999)
    L=t.read_text().splitlines(); h=L[0].split("\t"); ip,isg=h.index("P"),h.index("sig_bonf")
    out=[L[0]]
    for ln in L[1:]:
        f=ln.split("\t"); f[isg]=str(int(float(f[ip])<thr)); out.append("\t".join(f))
    t.write_text("\n".join(out)+"\n")
    s.update(threshold_bonf=thr, anchors_sha256=hashlib.sha256(t.read_bytes()).hexdigest())
    sj.write_text(json.dumps(s, indent=1)); return t

def dom(A, tmp, tab, name, chrom):
    d=tmp/name
    return run(["ms", A["prep"], d, 0, "--dominance", tab, "--dominance-boot", 20,
                "--dominance-gap", 0, "--chrom", chrom]+F.MS_OPTS), d/"y.dominance.tsv"

A=F.analysis(); tmp=pathlib.Path(tempfile.mkdtemp())
tab=loose(tmp)
print("== 1 untouched run merges")
rc,c1=dom(A,tmp,tab,"c1","1"); rc2,c2=dom(A,tmp,tab,"c2","2")
rc3=run(["dominance-merge", tmp/"mg"/"y", c1, c2])
print("   dom rc", rc, rc2, "| merge rc", rc3)

print("== 2 sidecar label edit must be refused")
js=c1.with_name("y.dominance.json"); J=json.loads(js.read_text())
e=[x for x in J["raw_primary"] if x.get("k_lo") is not None][0]; orig=e["k_lo"]; e["k_lo"]=orig+5.0
js.write_text(json.dumps(J))
rc4=run(["dominance-merge", tmp/"mg"/"y2", c1, c2])
print("   edited k_lo -> merge rc", rc4)
J=json.loads(js.read_text())
for x in J["raw_primary"]:
    if x.get("k_lo") is not None and abs(x["k_lo"]-orig-5.0)<1e-9: x["k_lo"]=orig
js.write_text(json.dumps(J))

print("== 3 the scan's own untestable locus must be merged")
orig_fit=LR.Unit.fit; seen={"n":0}
def fit(self, y):
    seen["n"]+=1
    if seen["n"]==1:
        out={k:float("nan") for k in ("pDOM1","theta","astar","P","a","d","k","k_plug")}
        out.update(pA=1e-12, nk=int(self.nk), df2=int(self.n-self.Q.shape[1]), dfa=self.dfa,
                   nfrac_copies=self.nfrac, lrd_testable=0,
                   lrd_reason="product column in span of additive model")
        return out, None
    return orig_fit(self, y)
LR.Unit.fit=fit
try:
    rc,c1=dom(A,tmp,tab,"u1","1"); rc2,c2=dom(A,tmp,tab,"u2","2")
finally:
    LR.Unit.fit=orig_fit
T=list(csv.DictReader(open(c1),delimiter="\t")); un=[r for r in T if r["lrd_testable"]=="0"]
print("   untestable rows in run:", len(un), "| pDOM1 cell:", un[0]["pDOM1"] if un else None)
rc5=run(["dominance-merge", tmp/"mg"/"y3", c1, c2])
M=list(csv.DictReader(open((tmp/"mg"/"y3").with_name("y3.dominance.tsv")),delimiter="\t"))
print("   merge rc", rc5, "| loci", len(M))
print("   ", [(r["locus"], r["reproduced"], r["lrd_testable"], r["lead_p"], r["lead_p_recomputed"]) for r in M])
print("   all reproduced", all(str(r["reproduced"]).lower() in ("1","true","1.0") for r in M))
v=__import__("hapdc").__version__
print("== wheel", v, "| PASS" if (rc==0 and rc2==0 and rc3==0 and rc4!=0 and rc5==0
      and all(str(r["reproduced"]).lower() in ("1","true","1.0") for r in M)) else "| FAIL")

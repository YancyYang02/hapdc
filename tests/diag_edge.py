
import sys, os, json, csv, tempfile
sys.path.insert(0, r"D:\Codex\hapdc_work\v076\hapdc-0.7.6\tests")
sys.path.insert(0, r"D:\Codex\hapdc_work\v076\hapdc-0.7.6")
import fixture071 as F
from hapdc import cli, lrd as LR
orig=LR.anchor_eval
seen={"n":0}
def ev(*a,**k):
    out=orig(*a,**k); seen["n"]+=1
    if out is not None and seen["n"]==1:
        print("PATCH applied; fr before", out.get("k_boot_frac_abs_gt5"), "boot_B", out.get("boot_B"), "ok", out.get("k_boot_ok"), flush=True)
        out["k_boot_frac_abs_gt5"]=0.20000005
    return out
LR.anchor_eval=ev
tmp=tempfile.mkdtemp()
A=F.analysis()
# loose table
import hashlib
t,sj=F.copy_shard(A["ms"]["all"], os.path.join(tmp,"loose"))
s=json.loads(open(sj).read()); R=list(csv.DictReader(open(t),delimiter="\t"))
thr=min(sorted(float(r["P"]) for r in R)[-1]*1.0001,0.999)
L=open(t).read().splitlines(); h=L[0].split("\t"); ip,isg=h.index("P"),h.index("sig_bonf")
o=[L[0]]
for ln in L[1:]:
    f=ln.split("\t"); f[isg]=str(int(float(f[ip])<thr)); o.append("\t".join(f))
open(t,"w").write("\n".join(o)+"\n")
s.update(threshold_bonf=thr, anchors_sha256=hashlib.sha256(open(t,"rb").read()).hexdigest())
open(sj,"w").write(json.dumps(s,indent=1))
d=os.path.join(tmp,"c1")
rc=cli.main([str(x) for x in ["ms",A["prep"],d,"0","--dominance",t,"--dominance-boot",20,"--dominance-gap",0,"--dominance-fdr",0.9,"--chrom","1"]+F.MS_OPTS])
cli._MS_CTX.clear()
tp=os.path.join(d,"y.dominance.tsv"); jp=os.path.join(d,"y.dominance.json")
rows=list(csv.DictReader(open(tp),delimiter="\t")); js=json.loads(open(jp).read())
ci=LR.COLS.index
raw={ (str(x["chrom"]),str(x["locus"]),str(x["lead_start"])):x for x in js["raw_primary"]}
for r in rows:
    k=(r["chrom"],r["locus"],r["lead_start"])
    x=raw.get(k)
    print("locus",r["locus"],"nonadd",r["nonadditive"],"k_stable",r["k_stable"],
          "| printed fr",r["k_boot_frac_abs_gt5"],"json fr",x and x.get("k_boot_frac_abs_gt5"),
          "| boot_B",r["boot_B"],"ok",r["k_boot_ok"],"k",r["k"],r["k_lo"],r["k_hi"], flush=True)


import os,sys,csv,tempfile,json
sys.path.insert(0,r"D:\Codex\hapdc_work\v076\hapdc-0.7.6\tests"); sys.path.insert(0,r"D:\Codex\hapdc_work\v076\hapdc-0.7.6")
import fixture071 as F
from hapdc import cli
tmp=tempfile.mkdtemp(); A=F.analysis()
t,sj=F.copy_shard(A["ms"]["all"], os.path.join(tmp,"loose"))
import hashlib
s=json.loads(open(sj).read()); R=list(csv.DictReader(open(t),delimiter="\t"))
thr=min(sorted(float(r["P"]) for r in R)[-1]*1.0001,0.999)
L=open(t).read().splitlines(); h=L[0].split("\t"); ip,isg=h.index("P"),h.index("sig_bonf")
o=[L[0]]
for ln in L[1:]:
    f=ln.split("\t"); f[isg]=str(int(float(f[ip])<thr)); o.append("\t".join(f))
open(t,"w").write("\n".join(o)+"\n")
s.update(threshold_bonf=thr, anchors_sha256=hashlib.sha256(open(t,"rb").read()).hexdigest()); open(sj,"w").write(json.dumps(s,indent=1))
d=os.path.join(tmp,"all")
cli.main([str(x) for x in ["ms",A["prep"],d,"0","--dominance",t,"--dominance-boot",20,"--dominance-gap",0]+F.MS_OPTS])
cli._MS_CTX.clear()
rows=list(csv.DictReader(open(os.path.join(d,"y.dominance.tsv")),delimiter="\t"))
tot=chg=0; wid_new=wid_old=0
for r in rows:
    for k,v in r.items():
        if not v: continue
        try: fv=float(v)
        except ValueError: continue
        short="%.6g"%fv
        tot+=1; wid_new+=len(v); wid_old+=len(short)
        if short!=v: chg+=1
print("cells",tot,"narrowed-differs",chg,"chars old",wid_old,"new",wid_new)
for c in ("k","k_lo","k_hi"):
    print(c, repr(rows[0][c]), "| %.6g", "%.6g"%float(rows[0][c]))

"""Build the Milestone 1 PDF from manuscript.md and the project's frozen evidence."""
import csv
import hashlib
from html import escape
import json
from pathlib import Path
import re
import shutil

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Frame, Image as FlowImage, Paragraph, Spacer, Table, TableStyle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PLOTS = HERE / "figures"
A = ROOT / "results/milestone1_comprehensive_v3"
B = ROOT / "results/milestone1_supplementary_test_v3"
E = B / "submission_evidence"
F = ROOT / "features"
SHORT = dict(zip(("color","lbp","glcm","hog","hog_pooled","all_handcrafted","vit","sift_bovw_200","all_features"),
                 ("Color","LBP","GLCM","Standard HOG","Pooled HOG","Handcrafted","ViT-B/16","SIFT-BoVW","ALL"),strict=True))
KS = (3,5,9,15)
INK,MUTED,TEAL,RULE,LIGHT = map(colors.HexColor,("#1B2430","#445467","#005A64","#CBD5DD","#EFF5F6"))
W,H=A4
M=48
LIVE=W-2*M


def read_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def obj(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def close(left,right):
    return abs(float(left)-float(right)) <= 2e-14


def score(r,prefix):
    return f'{100*float(r[prefix+"accuracy"]):.2f} / {float(r[prefix+"macro_F1"]):.4f}'


class Evidence:
    def __init__(self):
        self.t={i:read_rows(next(E.glob(f"table_1_{i}_*.csv"))) for i in range(1,6)}
        self.lock=obj(A/"validation_lock.json")
        self.rank=obj(A/"rankings.json")
        self.test=read_rows(B/"val_vs_test.csv")
        self.cases={r["case_id"]:r for r in self.test}
        self.full={r["feature_key"]:r for r in self.t[2]}
        self.grid={(r["feature_key"],r["distance"],int(r["K"])):r for r in self.t[3]}
        self.cost={(r["section"],r["feature"],r["split"].lower()):r for r in self.t[5]}
        self.splits={s:read_rows(F/f"milestone1_comprehensive_v3/{s}_row_manifest.csv")
                     for s in ("train","val","test")}
        self.cm={}
        self.verify()

    def verify(self):
        run=obj(B/"reproducibility.json")
        assert sha(A/"validation_lock.json")==run["lock_sha256"]
        for name,checksum in run["files_sha256"].items():
            assert sha(B/name)==checksum, name
        submission=obj(E/"verification.json")
        assert submission["authorized_lock_sha256"]==run["lock_sha256"]
        for name,checksum in submission["evidence_sha256"].items():
            assert sha(E/name)==checksum, name
        val_assets=A/"submission_evidence"
        for name,checksum in obj(val_assets/"evidence_provenance.json")["files_sha256"].items():
            assert sha(val_assets/name)==checksum, name
        assert [len(x) for x in self.t.values()]==[9,9,72,12,227]
        assert len(self.grid)==72 and len(self.cases)==30 and len(self.lock["class_names"])==37
        assert [len(r) for r in self.splits.values()]==[2944,736,3669]
        assert len({r["oxford_image_id"] for s in self.splits.values() for r in s})==7349
        assert self.t[1]==read_rows(A/"submission_evidence/table_1_1_preprocessing.csv")
        for i,name in ((3,"knn_grid_val.csv"),(4,"mrmr_val.csv")):
            for r,s in zip(self.t[i],read_rows(A/name),strict=True):
                assert all(r[k]==s[k] for k in ("feature_key","K","distance","VAL_accuracy","VAL_macro_F1","prediction_s")),r
        locked={r["case_id"]:r for r in self.lock["cases"]}
        support=np.bincount([int(r["class_id"]) for r in self.splits["test"]],minlength=37)
        for r in self.test:
            name=r["case_id"]
            selected=locked[name]
            assert all(close(r[k],selected[k]) for k in ("VAL_accuracy","VAL_macro_F1","K","feature_count"))
            assert r["distance"]==selected["distance"]
            matrix=np.load(B/"confusion"/f"{name}.npy",allow_pickle=False)
            assert matrix.shape==(37,37) and np.all(matrix>=0)
            np.testing.assert_array_equal(matrix.sum(1),support)
            assert close(matrix.trace()/matrix.sum(),r["TEST_accuracy"])
            assert close(np.mean(2*matrix.diagonal()/np.maximum(1,matrix.sum(0)+support)),r["TEST_macro_F1"])
            self.cm[name]=matrix
        for k,full in self.full.items():
            for prefix,variant in (("1NN","1nn"),("KNN","knn")):
                for field in ("VAL_accuracy","VAL_macro_F1","TEST_accuracy","TEST_macro_F1"):
                    assert close(full[f"{prefix}_{field}"],self.cases[f"{k}__{variant}"][field])
            winner=max((r for r in self.t[3] if r["feature_key"]==k),
                       key=lambda r:(float(r["VAL_accuracy"]),float(r["VAL_macro_F1"])))
            assert winner["selected_on_VAL"]=="True" and winner["K"]==full["tuned_K"]
            assert winner["distance"]==full["tuned_distance"]
        for r in self.t[4]:
            key,count=r["feature_key"],int(r["selected_features"])
            case=self.cases[f"{key}__mrmr_{count}"]
            assert all(close(r[k],case[k]) for k in ("TEST_accuracy","TEST_macro_F1","TEST_prediction_s"))
            assert list(map(int,r["selected_indices_in_rank_order"].split()))==self.rank[key]["indices"][:count]

    def table(self,name):
        if name=="splits":
            data=[]
            for s,rs in self.splits.items():
                support=np.bincount([int(r["class_id"]) for r in rs])
                data.append([s.upper(),f"{len(rs):,}",f"{support.min()}–{support.max()}",f"{s}_indices.npy"])
            return "Table 2.1. Fixed splits and observed support per breed.",["Split","Images","Per breed","Index file"],data,[1,1,1,2]
        if name=="preprocess":
            data=[[r["configuration"],r["feature_count"],score(r,"VAL_"),*(ms(r[k]) for k in
                   ("preprocessing_s_per_image","lbp_extraction_s_per_image","prediction_s_per_VAL_image"))]
                  for r in self.t[1]]
            return "Table 1.1. One-factor preprocessing ablations. VAL accuracy (%) / macro-F1 and ms/image.",["Variant","D","VAL Acc / F1","Prep.","Extract","1-NN"],data,[2.7,.5,1.55,.8,.8,.8]
        if name=="vectors":
            spans=((0,90),(90,260),(260,308),(308,2072),(2072,2216),(0,2216),(2216,2984),(2984,3184),(0,3184))
            data=[[SHORT[k],*(f"{len(s):,} × {int(r['features']):,}" for s in self.splits.values()),
                   f"[{lo}, {hi})"] for (k,r),(lo,hi) in zip(self.full.items(),spans,strict=True)]
            assert all(hi-lo==int(r["features"]) for r,(lo,hi) in zip(self.full.values(),spans,strict=True))
            return "Table 2.4. Authoritative matrix shapes and half-open ALL column ranges.",["Set","TRAIN","VAL","TEST","ALL range"],data,[1.32,1.2,1.16,1.2,1.14]
        if name=="vit":
            block=4*(768**2+768)+2*768*3072+3072+768+4*768
            ns=((16*16*3+1)*768,198*768,12*block,2*768)
            backbone=sum(ns)
            assert backbone+769000==86567656
            labels=("Patch projection","Position embeddings and CLS token","Twelve encoder blocks","Final layer norm",
                    "Frozen model with Identity head","Excluded 1,000-way ImageNet head","Original model with head")
            return "Table 2.2. Parameter accounting for TorchVision ViT-B/16.",["Component","Parameters"],[[k,f"{v:,}"] for k,v in zip(labels,(*ns,backbone,769000,backbone+769000))],[3,1.15]
        if name=="sift":
            archive=read_rows(ROOT/"results/knn_grid_sift_bovw_required_val.csv")
            best=[max((r for r in archive if int(r["vocabulary_size"])==size),
                      key=lambda r:(float(r["VAL_accuracy"]),float(r["VAL_macro_F1"]))) for size in (100,200,500)]
            return "Table 2.3. Best VAL settings by SIFT vocabulary size in Notebook 08.",["Words","K","Distance","VAL Acc (%) / F1"],[[r["vocabulary_size"],r["K"],r["distance"],score(r,"VAL_")] for r in best],[1,.8,1,2]
        if name=="full":
            data=[[SHORT[k],r["features"],*(score(r,p) for p in
                    ("1NN_VAL_","1NN_TEST_","KNN_VAL_","KNN_TEST_"))] for k,r in self.full.items()]
            return "Table 1.2. Full sets. Accuracy (%) / macro-F1. TEST values are supplementary.",["Feature set","D","1-NN VAL","1-NN TEST","KNN VAL","KNN TEST"],data,[1.37,.56,1.25,1.25,1.25,1.25]
        if name in ("grid","gridcost"):
            data=[]
            for k in self.full:
                for d in ("euclidean","cosine"):
                    selected=[self.grid[k,d,x] for x in KS]
                    cells=[ms(r["prediction_s_per_VAL_image"]) if name=="gridcost" else
                           score(r,"VAL_")+(" *" if r["selected_on_VAL"]=="True" else "") for r in selected]
                    if name=="gridcost":
                        baseline=self.cost["1-NN inference",k,"val"]["seconds_per_image"]
                        cells.insert(0,ms(baseline) if d=="euclidean" else "—")
                    data.append([SHORT[k] if d=="euclidean" else "",d,*cells])
            if name=="gridcost":
                return "Table 1.5b. VAL 1-NN and KNN prediction time per query (ms/image).", \
                    ["Feature","Distance","1-NN",*(f"K={k}" for k in KS)],data,[1.48,1.10,1,1,1,1,1]
            label=(
                "Table 1.3a. All KNN settings. VAL accuracy (%) / macro-F1. * marks the locked setting.")
            return label,["Feature","Distance",*(f"K={k}" for k in KS)],data,[1.35,1.02,1.25,1.25,1.25,1.25]
        if name=="winners":
            data=[[SHORT[k],r["tuned_K"],r["tuned_distance"],score(r,"KNN_VAL_"),score(r,"KNN_TEST_")]
                  for k,r in self.full.items()]
            return "Table 1.3b. VAL-selected settings with their supplementary TEST score pairs.",["Feature set","K","Distance","VAL Acc (%) / F1","TEST Acc (%) / F1"],data,[1.5,.45,1.05,1.5,1.5]
        if name=="mrmr":
            data=[[SHORT[r["feature_key"]],r["selected_features"],score(r,"VAL_"),score(r,"TEST_"),
                   r["selected_feature_groups"].replace("hog_pooled:","pooled:").replace("sift_bovw_200:","SIFT:")]
                  for r in self.t[4]]
            return "Table 1.4. TRAIN-only mRMR prefixes and selected feature groups. Accuracy (%) / macro-F1.",["Feature set","k","VAL","TEST","Columns by group"],data,[1.2,.44,1.30,1.30,2.85]
        if name=="extraction":
            data=[]
            splits=("train","val","test")
            def amounts(label,parts,which):
                return [ms(sum(float(self.cost[p,label,s]["seconds_per_image"]) for p in parts)) for s in which]
            for k in self.full:
                if k in ("color","all_handcrafted"):
                    label="Color preprocessing and extraction" if k=="color" else "Handcrafted-2216"
                    timing=amounts(label,["extraction"],splits[:1])+["—","—"]
                elif k=="lbp":
                    raw=obj(F/"milestone1_revision_v2/test_only/feature_manifest.json")
                    frozen=raw["timing"]["test"]["histogram_equalization"]
                    seconds=(frozen["preprocessing_total_s"]+frozen["lbp_extraction_total_s"])/frozen["images"]
                    timing=amounts("LBP",["preprocessing_total_s","lbp_extraction_total_s"],splits[:2])+[ms(seconds)]
                elif k=="glcm":
                    timing=amounts("GLCM-48",["preprocessing_s","descriptor_s"],splits)
                elif k=="all_features":
                    timing=["—"]*3
                else:
                    label={"vit":"Frozen ViT-B/16","hog":"Standard HOG","hog_pooled":"Pooled HOG","sift_bovw_200":"SIFT-BoVW-200"}[k]
                    timing=amounts(label,["historical extraction"],splits)
                peak=int(self.cost["peak resident memory",k,""]["peak_resident_bytes"])/2**20
                data.append([SHORT[k],*timing,f"{peak:.1f}"])
            return "Table 1.5a. Reported extraction means (ms/image) and VAL worker resident peaks (MiB).",["Features","TRAIN","VAL","TEST","CPU peak"],data,[1.8,1,1,1,1.1]
        if name=="selectioncost":
            data=[[SHORT[r["feature_key"]],r["selected_features"],
                   (f'{float(r["shared_train_ranking_s"]):.3f}' if r["selected_features"]=="20" else "shared"),
                   ms(r["prediction_s_per_VAL_image"]),ms(r["TEST_prediction_s_per_image"])] for r in self.t[4]]
            return "Table 1.5c. Shared TRAIN ranking time (s) and mRMR-prefix inference (ms/image).",["Feature set","k","Ranking (s)","VAL ms/img","TEST ms/img"],data,[1.5,.5,1.1,1.1,1.1]
        if name in ("testcost1","testcost2"):
            mrmr=name=="testcost2"
            data=[[case_label(r),ms(r["scaling_s"],2),ms(r["neighbor_setup_s"],2),f'{float(r["TEST_prediction_s"]):.3f}',
                   ms(r["TEST_prediction_s_per_image"])] for r in self.test if r["variant"].startswith("mrmr")==mrmr]
            title="Table 1.5e. Supplementary TEST timing for mRMR subsets." if mrmr else "Table 1.5d. Supplementary TEST timing for full sets."
            return title,["Case","Scaling ms","Setup ms","Predict s","ms/image"],data,[2.4,1,1,1,1]
        if name=="classkey":
            names=self.lock["class_names"]
            data=[[f"{i}   {names[i]}",f"{i+19}   {names[i+19]}" if i+19<37 else ""] for i in range(19)]
            return "Table A.1. Zero-based class IDs used in Figures 12–19.",["Classes 0–18","Classes 19–36"],data,[1,1]
        raise KeyError(name)


def ms(seconds,decimals=3):
    return f"{1000*float(seconds):.{decimals}f}"


def case_label(row):
    variant=row["variant"]
    name={"1nn":"1-NN","knn":"tuned KNN"}.get(variant,variant.upper().replace("_","-"))
    return f'{SHORT[row["feature_key"]]} · {name}'


def render_figures(e):
    PLOTS.mkdir(exist_ok=True)
    assets={
        "preprocessing_examples":"features/milestone1_revision_v2/figures/preprocessing_before_after.png",
        "preprocessing_histograms":"features/milestone1_revision_v2/figures/preprocessing_histograms_by_units.png",
        "ablation_val":"docs/milestone1_assets/revision_v2/preprocessing_ablation_val_accuracy.png",
        "train_feature_examples":"results/milestone1_comprehensive_v3/submission_evidence/train_glcm_entropy_and_descriptor_examples.png",
        "descriptor_overlays":"docs/milestone1_assets/revision_v2/train_original_descriptor_examples.png",
        "knn_accuracy":"results/milestone1_comprehensive_v3/submission_evidence/knn_val_accuracy_all_feature_sets.png",
        "knn_f1":"results/milestone1_comprehensive_v3/submission_evidence/knn_val_macro_f1_all_feature_sets.png",
        "mrmr_accuracy":"results/milestone1_comprehensive_v3/submission_evidence/mrmr_val_accuracy_four_representations.png",
    }
    for name,path in assets.items():
        shutil.copyfile(ROOT/path,PLOTS/f"{name}.png")
    mpl.rcParams.update({"font.family":"DejaVu Sans","axes.titlesize":10,
                         "axes.labelsize":9,"xtick.labelsize":8,"ytick.labelsize":8})

    def diagram(name,boxes,arrows,shape):
        fig,ax=plt.subplots(figsize=shape,layout="constrained")
        ax.set(xlim=(0,1),ylim=(0,1)); ax.axis("off")
        for x,y,w,h,title,detail in boxes:
            ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.008,rounding_size=0.012",
                                       facecolor="#eff5f6",edgecolor="#428088"))
            ax.text(x+w/2,y+h*.69,title,ha="center",va="center",fontsize=9.6,weight="bold",color="#005A64")
            ax.text(x+w/2,y+h*.31,detail,ha="center",va="center",fontsize=8.1,linespacing=1.18,color="#1B2430")
        for start,end in arrows:
            ax.annotate("",xy=end,xytext=start,arrowprops=dict(arrowstyle="->",color="#536676",lw=1.2))
        fig.savefig(PLOTS/f"{name}.png",dpi=300)
        plt.close(fig)

    boxes=[
        (.25,.81,.5,.15,"Fixed Oxford-IIIT Pet splits","Ordered image IDs and labels"),
        (.02,.52,.30,.16,"Handcrafted","Color · LBP · GLCM\nStandard and pooled HOG"),
        (.35,.52,.30,.16,"Frozen ViT-B/16","ImageNet weights\n768-value CLS vector"),
        (.68,.52,.30,.16,"SIFT-BoVW","TRAIN-only vocabulary\n200-value histogram"),
        (.14,.25,.72,.15,"Versioned features and dictionaries","Optional TRAIN mRMR · TRAIN-only scaling"),
        (.14,.02,.72,.15,"Nearest neighbors","VAL selection and lock · supplementary TEST evidence"),
    ]
    # Branch connectors leave the box above and enter the corresponding representation.
    arrows=[((.5,.80),(x,.69)) for x in (.17,.5,.83)]
    arrows.extend(((x,.51),(.5,.41)) for x in (.17,.5,.83))
    arrows.append(((.5,.24),(.5,.18)))
    diagram("pipeline",boxes,arrows,(7.6,3.7))
    boxes=[
        (.02,.74,.28,.21,"Input","RGB crop 3 × 224 × 224\nImageNet normalization"),
        (.36,.74,.28,.21,"Patch projection","16 × 16, stride 16\n196 patch tokens × 768"),
        (.70,.74,.28,.21,"Token sequence","Prepend CLS, add positions\n197 tokens × 768"),
        (.14,.38,.72,.22,"12 frozen Transformer encoder blocks","LayerNorm → 12-head self-attention → residual\nLayerNorm → 768 → 3072 → 768 MLP (GELU) → residual"),
        (.18,.035,.64,.20,"Final LayerNorm and CLS selection","Identity replaces the 1,000-way classifier\n768 values per image"),
    ]
    arrows=[((.31,.85),(.35,.85)),((.65,.85),(.69,.85)),((.84,.73),(.84,.61)),((.5,.37),(.5,.245))]
    diagram("vit_architecture",boxes,arrows,(7.6,3.7))

    val=[
        (100*float(r["1NN_VAL_accuracy"]),
         1000*float(e.cost["1-NN inference",k,"val"]["seconds_per_image"]),"1-NN") for k,r in e.full.items()
    ]
    for source,time_key,kind in ((e.t[3],"prediction_s_per_VAL_image","KNN grid"),
                                 (e.t[4],"prediction_s_per_VAL_image","mRMR"),
                                 (e.t[1],"prediction_s_per_VAL_image","Preprocessing")):
        val.extend((100*float(r["VAL_accuracy"]),1000*float(r[time_key]),kind) for r in source)
    assert len(val)==102
    test=[
        (100*float(r["TEST_accuracy"]),1000*float(r["TEST_prediction_s_per_image"]),
         {"1nn":"1-NN","knn":"Tuned KNN"}.get(r["variant"],"mRMR")) for r in e.test
    ]
    for data,split,name in ((val,"VAL","val_accuracy_cost"),(test,"TEST","accuracy_cost")):
        fig,ax=plt.subplots(figsize=(8.1,3.55),layout="constrained")
        for label,color,mark in zip(dict.fromkeys(p[2] for p in data),
                                    ("#0F6470","#A04626","#55448A","#577140"),("o","^","s","D")):
            points=[(x,y) for y,x,k in data if k==label]
            ax.scatter(*np.asarray(points).T,label=label,color=color,marker=mark,s=28,alpha=.86,
                       edgecolors="white",linewidths=.35)
        top=max(data)
        ax.annotate("ViT cosine K=9",xy=(top[1],top[0]),xytext=(22,-16),textcoords="offset points",
                    arrowprops={"arrowstyle":"-","color":"#445467"},fontsize=8.5)
        ax.set(xscale="log",ylim=(0,100),xlabel="Prediction time per cached vector (ms, log scale)",
               ylabel=f"{split} accuracy (%)")
        ax.grid(color="#e1e8ec",linewidth=.65); ax.set_axisbelow(True)
        ax.legend(loc="center right",frameon=False,fontsize=8.4)
        fig.savefig(PLOTS/f"{name}.png",dpi=300); plt.close(fig)

    for first in range(0,len(e.test),4):
        entries=e.test[first:first+4]
        height=7.75 if len(entries)>2 else 3.95
        fig,axes=plt.subplots((len(entries)+1)//2,2,figsize=(7.8,height),layout="constrained")
        active=[]
        for ax,r in zip(axes.flat,entries):
            name=r["case_id"]
            counts=e.cm[name]
            image=ax.imshow(100*counts/counts.sum(1,keepdims=True),
                            norm=mpl.colors.PowerNorm(gamma=.5,vmin=0,vmax=100),
                            cmap="Blues",interpolation="nearest")
            ax.set(title=f'{case_label(r)} ({100*float(r["TEST_accuracy"]):.2f}%)',
                   xlabel="Predicted class",ylabel="True class",xticks=range(0,37,6),yticks=range(0,37,6))
            active.append(ax)
        for other in list(axes.flat)[len(active):]:
            other.axis("off")
        fig.colorbar(image,ax=active,label="Percent within true class",shrink=.82,pad=.025,
                     ticks=(0,5,10,25,50,75,100))
        fig.savefig(PLOTS/f"confusion_{first//4+1}.png",dpi=265)
        plt.close(fig)


def setup_fonts():
    base=Path(mpl.get_data_path())/"fonts/ttf"
    for name,file in (("Serif","DejaVuSerif.ttf"),("Serif-Bold","DejaVuSerif-Bold.ttf"),
                      ("Sans","DejaVuSans.ttf"),("Sans-Bold","DejaVuSans-Bold.ttf"),
                      ("Mono","DejaVuSansMono.ttf")):
        pdfmetrics.registerFont(TTFont(name,str(base/file)))
    for face in ("Sans","Serif"):
        pdfmetrics.registerFontFamily(face,normal=face,bold=face+"-Bold",italic=face,boldItalic=face+"-Bold")


def inline(s):
    s=escape(str(s),quote=False)
    s=re.sub(r"\*\*(.+?)\*\*",lambda m:f"<b>{m[1]}</b>",s)
    return re.sub(r"\x60([^\x60]+)\x60",lambda m:f'<font name="Mono" size="8.5">{m[1]}</font>',s)


def style(name,**changes):
    defaults=dict(fontName="Serif",fontSize=10.25,leading=15.1,textColor=INK,spaceAfter=9.5)
    return ParagraphStyle(name,**(defaults|changes))


def table_flow(e,name):
    caption,header,body,widths=e.table(name)
    caption_style=style("caption",fontName="Sans-Bold",fontSize=9.0,leading=12,spaceAfter=7)
    header_style=style("thead",fontName="Sans-Bold",fontSize=8.2,leading=10.5,textColor=TEAL,spaceAfter=0)
    normal=style("cell",fontName="Sans",fontSize=8.45,leading=10.8,spaceAfter=0)
    right=style("numeric",fontName="Sans",fontSize=8.45,leading=10.8,spaceAfter=0,alignment=TA_RIGHT)
    cells=[[Paragraph(inline(x),header_style) for x in header]]
    for row in body:
        cells.append([Paragraph(inline(x),normal if i==0 or re.search(r"[A-Za-z]",str(x)) else right)
                      for i,x in enumerate(row)])
    tab=Table(cells,colWidths=[LIVE*x/sum(widths) for x in widths],hAlign="LEFT")
    tab.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),LIGHT),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F5F8FA")]),
        ("LINEBELOW",(0,0),(-1,0),.6,RULE),("LINEBELOW",(0,-1),(-1,-1),.6,RULE),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),6),
        ("RIGHTPADDING",(0,0),(-1,-1),6),("TOPPADDING",(0,0),(-1,-1),3.5),
        ("BOTTOMPADDING",(0,0),(-1,-1),3.5),
    ]))
    return [Paragraph(inline(caption),caption_style),tab,Spacer(1,12)]


def image_flow(part):
    name,height,caption=(x.strip() for x in part.split("|",2))
    path=PLOTS/f"{name}.png"
    with Image.open(path) as image:
        w,h=image.size
    scale=min(LIVE/w,float(height)/h)
    display=FlowImage(str(path),width=w*scale,height=h*scale)
    display.hAlign="CENTER"
    note=style("figcaption",fontName="Sans",fontSize=9.15,leading=12.2,spaceBefore=6,spaceAfter=10)
    return [display,Paragraph(inline(caption),note)]


def cover(c,contributors):
    c.setFillColor(TEAL); c.rect(M,H-92,LIVE,3,fill=1,stroke=0)
    c.setFillColor(INK); c.setFont("Sans-Bold",12)
    c.drawString(M,H-72,"AIN SHAMS UNIVERSITY  /  FACULTY OF ENGINEERING")
    c.setFont("Sans",11); c.drawString(M,H-115,"Mechatronics Engineering Department")
    c.setFillColor(TEAL); c.setFont("Sans-Bold",14)
    c.drawString(M,H-211,"CSE480 MACHINE VISION  /  MILESTONE 1")
    c.setFillColor(INK); c.setFont("Serif-Bold",31)
    c.drawString(M,H-269,"Feature representations")
    c.drawString(M,H-312,"for pet breed recognition")
    c.setFont("Serif",15); c.drawString(M,H-351,"Oxford-IIIT Pet · Nearest-neighbor classification")
    c.setStrokeColor(RULE); c.line(M,H-430,W-M,H-430)
    c.setFont("Sans-Bold",10); c.setFillColor(TEAL)
    c.drawString(M,H-463,"TEAM MEMBERS")
    c.setFont("Sans",11); c.setFillColor(INK)
    for i,person in enumerate(contributors):
        c.drawString(M,H-489-i*23,person["name_and_id"])
    c.setFont("Sans",10); c.drawString(M,86,"Fall 2026  ·  2 December 2026")


def build(e):
    setup_fonts()
    filename=HERE/"CSE480_Milestone1_Final_Report.pdf"
    c=Canvas(str(filename),pagesize=A4,pageCompression=1,invariant=1)
    c.setTitle("Feature representations for pet breed recognition")
    c.setAuthor("CSE480 Milestone 1 project team")
    c.setSubject("Oxford-IIIT Pet classification and reproducibility")
    contributors=obj(HERE/"contributors.json")
    assert len(contributors)==5
    cover(c,contributors); c.showPage()
    manuscript=(HERE/"manuscript.md").read_text(encoding="utf-8")
    sections=re.split(r"^@page (.+)$",manuscript,flags=re.MULTILINE)
    pages=list(zip(sections[1::2],sections[2::2],strict=True))
    assert not sections[0].strip() and pages[0][0]=="Executive summary"
    assert sum(name=="Executive summary" for name,_ in pages)==1
    overflow=[]
    for number,(name,content) in enumerate(pages,start=2):
        key=f"p{number}"
        c.bookmarkPage(key); c.addOutlineEntry(name,key)
        c.setStrokeColor(RULE); c.line(M,45,W-M,45)
        c.setFillColor(MUTED); c.setFont("Sans",8.3)
        c.drawString(M,30,"CSE480 · MACHINE VISION · FALL 2026")
        c.drawRightString(W-M,30,f"{number} / {len(pages)+1}")
        c.setFillColor(TEAL); c.setFont("Sans-Bold",8.8)
        c.drawString(M,H-40,"MILESTONE 1  /  OXFORD-IIIT PET")
        flow=[Paragraph(inline(name),style("title",fontSize=22,leading=28,spaceAfter=15))]
        for part in re.split(r"\n\s*\n",content.strip()):
            if not part: continue
            if part.startswith("@table "):
                flow.extend(table_flow(e,part[7:].strip()))
            elif part.startswith("@figure "):
                flow.extend(image_flow(part[8:]))
            elif part.startswith("## "):
                flow.append(Paragraph(inline(part[3:]),style("heading",fontName="Sans-Bold",fontSize=11.4,
                                      leading=15,spaceBefore=3,spaceAfter=5,textColor=TEAL)))
            elif part.startswith("@eq "):
                flow.append(Paragraph(inline(part[4:]),style("eq",fontName="Sans",fontSize=9.75,leading=14,
                                      leftIndent=14,spaceAfter=9,textColor=TEAL)))
            elif part=="@contributions":
                for slot,person in enumerate(contributors,1):
                    entry=f'**Member {slot} — {person["name_and_id"]}.** {person["contribution"]}'
                    flow.append(Paragraph(inline(entry),style("contribution")))
            else:
                flow.append(Paragraph(inline(part.replace("\n"," ")),style("body")))
        frame=Frame(M,57,LIVE,H-111,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
        frame.addFromList(flow,c)
        if flow:
            overflow.append((number,name,len(flow)))
        c.showPage()
    if overflow:
        raise ValueError(f"Pages with unplaced elements: {overflow}")
    c.save()
    print(f"{filename} | {len(pages)+1} pages | verified {len(e.cm)} TEST confusion matrices")


if __name__=="__main__":
    evidence=Evidence()
    render_figures(evidence)
    build(evidence)

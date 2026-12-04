"""Pillow-only English figures for the protocol-aligned controlled run."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

INK, GRAY, BLUE, RED, GREEN, GRID = "#1d2733", "#596574", "#2368a2", "#bd5626", "#26816b", "#dce2e8"
FONT = Path("C:/Windows/Fonts/arial.ttf")
ITALIC_FONT = Path("C:/Windows/Fonts/ariali.ttf")


def f(size, italic=False): return ImageFont.truetype(str(ITALIC_FONT if italic else FONT), size)
def text(d, xy, value, size=28, fill=INK, anchor=None): d.text(xy, value, font=f(size), fill=fill, anchor=anchor)


def bootstrap_stability_title(d, xy):
    """Draw panel (a)'s statistical notation without exposing TeX markup."""
    x, y = xy
    normal, italic, subscript = f(40), f(40, italic=True), f(25, italic=True)

    def put(value, font, dy=0):
        nonlocal x
        d.text((x, y + dy), value, font=font, fill=INK)
        x += d.textlength(value, font=font)

    put("(a) Bootstrap stability intervals (", normal)
    put("C", italic)
    put("c,d", subscript, 22)
    put(") and medians (", normal)
    w_start = x
    put("w", italic)
    d.line((w_start + 1, y + 4, x - 2, y + 4), fill=INK, width=2)
    put("c,d", subscript, 22)
    put(")", normal)


def make_figure1(out: Path):
    im = Image.new("RGB", (1900, 850), "white"); d = ImageDraw.Draw(im)
    text(d, (55, 35), "Figure 1 | Structure-gated selective authentication and certification", 42)
    text(d, (55, 94), "Protocol diagram; controlled implementation uses simulated frozen branch scores", 27, GRAY)
    boxes = [
        (55, 240, 335, 475, "Frozen inputs", "Semantic score\nGeometric score\nContext state\nDegradation probabilities"),
        (405, 240, 705, 475, "Offline admission", "Cluster bootstrap\nFisher-optimal weight CI\nInterior + direction +\nstability checks"),
        (775, 240, 1085, 475, "Online consensus", "Trajectory conformal set\nAll cells admitted\nCandidate-weight range\nwithin tolerance"),
        (1155, 240, 1450, 475, "Sequential policy", "Gated evidence update\nTwo stopping boundaries\nAccept / reject / abstain"),
        (1520, 240, 1845, 475, "Independent certificate", "Clopper-Pearson FAR UCB\nCoverage LCBs\nBonferroni allocation\nDistribution-scoped claim"),
    ]
    for i, (x0,y0,x1,y1,title,body) in enumerate(boxes):
        d.rounded_rectangle((x0,y0,x1,y1), radius=18, fill="#f6f8fa", outline=BLUE, width=3)
        text(d,(x0+22,y0+22),title,29,BLUE)
        for j,line in enumerate(body.splitlines()): text(d,(x0+22,y0+78+j*37),line,22,INK)
        if i < len(boxes)-1:
            d.line((x1+12,357,boxes[i+1][0]-18,357),fill=GRAY,width=5)
            d.polygon([(boxes[i+1][0]-18,348),(boxes[i+1][0]-2,357),(boxes[i+1][0]-18,366)],fill=GRAY)
    text(d,(55,600),"Data separation",29,BLUE)
    text(d,(55,650),"D_train  ->  D_adm  ->  D_conf  ->  D_thr  ->  frozen policy  ->  D_cert",35)
    text(d,(55,730),"OOD screen recapture is evaluated separately and is outside the nominal certificate.",28,RED)
    im.save(out / "figure1_protocol_overview.png", dpi=(300,300))


def make_figure2(admission: pd.DataFrame, sensitivity: pd.DataFrame, out: Path):
    im=Image.new("RGB",(1900,1160),"white"); d=ImageDraw.Draw(im)
    text(d,(55,30),"Figure 2 | Structural admission and consensus sensitivity",42)
    text(d,(55,88),"Synthetic protocol check - FF++ / SlowFast / SRM results pending",28,RED)
    # Panel a: 24 Bonferroni-adjusted intervals.
    x0,y0,x1,y1=110,240,910,890
    d.rectangle((x0,y0,x1,y1),outline=GRAY,width=2)
    gamma=0.10
    gx=lambda w:x0+w*(x1-x0)
    d.rectangle((gx(gamma),y0,gx(1-gamma),y1),fill="#eef6f3")
    d.line((gx(gamma),y0,gx(gamma),y1),fill=GREEN,width=3); d.line((gx(1-gamma),y0,gx(1-gamma),y1),fill=GREEN,width=3)
    for tick in np.linspace(0,1,6):
        x=gx(tick); d.line((x,y0,x,y1),fill=GRID,width=1); text(d,(x,y1+12),f"{tick:.1f}",24,anchor="mt")
    text(d,(x0,y0-48),"(a) Cell-wise Fisher-optimal weight intervals",30)
    for i,row in admission.reset_index(drop=True).iterrows():
        y=y0+18+i*(y1-y0-36)/23
        color=GREEN if row.admitted else RED
        d.line((gx(row.ci_low),y,gx(row.ci_high),y),fill=color,width=4)
        x=gx(row.w_median); d.ellipse((x-5,y-5,x+5,y+5),fill=color)
    text(d,((x0+x1)/2,y1+64),"Residual-branch weight w",28,anchor="mt")
    text(d,(x0,y1+105),"Green: admitted; red: rejected. Shaded region: [0.10, 0.90].",24,GRAY)
    # Panel b: sensitivity heatmap.
    hx0,hy0,hx1,hy1=1080,280,1800,820
    text(d,(1040,192),"(b) Gate activation under gamma / consensus tolerance",30)
    gammas=sorted(sensitivity.gamma.unique()); eps=sorted(sensitivity.epsilon_w.unique())
    cw=(hx1-hx0)/len(eps); ch=(hy1-hy0)/len(gammas)
    values=sensitivity.set_index(["gamma","epsilon_w"])
    for r,g in enumerate(gammas):
        for c,e in enumerate(eps):
            cov=100*values.loc[(g,e),"gate_activation"]
            shade=int(np.clip(245-(cov-30)*2,135,245))
            fill=(shade,245,min(250,shade+15))
            box=(hx0+c*cw,hy0+r*ch,hx0+(c+1)*cw,hy0+(r+1)*ch)
            d.rectangle(box,fill=fill,outline="white",width=3)
            text(d,((box[0]+box[2])/2,(box[1]+box[3])/2),f"{cov:.1f}%",27,anchor="mm")
    for c,e in enumerate(eps): text(d,(hx0+(c+.5)*cw,hy1+14),f"{e:.2f}",25,anchor="mt")
    for r,g in enumerate(gammas): text(d,(hx0-15,hy0+(r+.5)*ch),f"{g:.2f}",25,anchor="rm")
    text(d,((hx0+hx1)/2,hy1+58),"Consensus tolerance epsilon_w",27,anchor="mt")
    text(d,(hx0-75,hy0-42),"gamma",27,anchor="mm")
    full=admission.admitted.sum(); text(d,(1040,930),f"Admitted cells at gamma=0.10: {full}/24",28)
    text(d,(1040,980),"Intervals use sequence-source cluster bootstrap.",27,GRAY)
    text(d,(55,1080),"All plotted values come from the controlled synthetic run and are not manuscript measurements.",29,RED)
    im.save(out / "figure2_structural_admission.png", dpi=(300,300))


def make_chapter3_figure2(
    admission: pd.DataFrame,
    rejected: pd.DataFrame,
    out: Path,
    all_cells: pd.DataFrame,
    mechanism: pd.DataFrame,
):
    """Render a compact two-panel structural-admission diagnostic."""
    if len(admission) != 24 or len(rejected) != 7:
        raise ValueError("Figure 2 requires 24 admission units and 7 rejected units")
    im=Image.new("RGB",(1700,2290),"white"); d=ImageDraw.Draw(im)
    text(d,(55,25),"Figure 2 | Structural admission and rejected-unit validation",48)
    text(d,(55,90),"Controlled synthetic check - real FF++ results pending",34,RED)

    degradation_order={"H.264":0,"Gaussian blur":1,"Combined":2}
    short={"H.264":"H","Gaussian blur":"B","Combined":"H+B"}

    # Panel (a): admitted units first, rejected units second.
    work=(admission.copy()
          .assign(_group=lambda frame:(~frame.admitted.astype(bool)).astype(int),
                  _order=lambda frame:frame.degradation.map(degradation_order))
          .sort_values(["_group","state","_order"])
          .drop(columns=["_group","_order"]).reset_index(drop=True))
    work["cell"]=[f"c{int(row.state)+1}-{short[row.degradation]}" for _,row in work.iterrows()]
    x0,y0,x1,y1=310,250,1570,1165
    d.rectangle((x0,y0,x1,y1),outline=GRAY,width=3)
    gamma=0.10; gx=lambda w:x0+w*(x1-x0)
    d.rectangle((gx(gamma),y0,gx(1-gamma),y1),fill="#eef6f3")
    for tick in np.linspace(0,1,6):
        x=gx(tick); d.line((x,y0,x,y1),fill=GRID,width=2)
        text(d,(x,y1+12),f"{tick:.1f}",29,anchor="mt")
    d.line((gx(gamma),y0,gx(gamma),y1),fill=GREEN,width=8)
    d.line((gx(1-gamma),y0,gx(1-gamma),y1),fill=GREEN,width=8)
    text(d,(gx(gamma)+10,y0+10),"γ = 0.10",23,GREEN)
    text(d,(gx(1-gamma)-10,y0+10),"1−γ = 0.90",23,GREEN,anchor="ra")
    bootstrap_stability_title(d,(55,y0-62))
    row_y=[]
    for i,row in work.iterrows():
        y=y0+30+i*(y1-y0-60)/23; row_y.append(y)
        admitted=bool(row.admitted); color=GREEN if admitted else RED
        d.line((gx(row.ci_low),y,gx(row.ci_high),y),fill=color,width=6)
        x=gx(row.w_median)
        if admitted:
            d.ellipse((x-8,y-8,x+8,y+8),fill=color)
        else:
            d.polygon([(x,y-11),(x+11,y),(x,y+11),(x-11,y)],fill=color)
        text(d,(x0-18,y),row.cell,27,anchor="rm")
    admitted_count=int(work.admitted.sum())
    separator=(row_y[admitted_count-1]+row_y[admitted_count])/2
    d.line((x0-150,separator,x1,separator),fill=GRAY,width=3)
    text(d,(x1-15,row_y[0]),"Admitted",23,GREEN,anchor="ra")
    text(d,(x1-15,row_y[admitted_count]),"Rejected",23,RED,anchor="ra")
    text(d,((x0+x1)/2,y1+65),"Residual-branch weight (w)",37,anchor="mt")
    d.line((90,1270,155,1270),fill=GREEN,width=6); d.ellipse((113,1262,129,1278),fill=GREEN)
    text(d,(170,1251),"Admitted",27,GREEN)
    d.line((375,1270,440,1270),fill=RED,width=6); d.polygon([(407,1259),(418,1270),(407,1281),(396,1270)],fill=RED)
    text(d,(455,1251),"Rejected",27,RED)

    # Panel (b): only the seven rejected units, with direct delta labels.
    rejected=(rejected.assign(_order=rejected.degradation.map(degradation_order))
              .sort_values(["state","_order"]).drop(columns="_order").reset_index(drop=True))
    rejected["cell"]=[f"c{int(row.state)+1}-{short[row.degradation]}" for _,row in rejected.iterrows()]
    bx0,by0,bx1,by1=310,1490,1570,1950
    all_lows=np.r_[rejected.ci_low_pp.to_numpy(float),rejected.median_ci_low_pp.to_numpy(float)]
    all_highs=np.r_[rejected.ci_high_pp.to_numpy(float),rejected.median_ci_high_pp.to_numpy(float)]
    xmin=10.0*np.floor(min(-4.0,float(all_lows.min())-2.0)/10.0)
    xmax=10.0*np.ceil(max(4.0,float(all_highs.max())+5.0)/10.0)
    bgx=lambda value:bx0+(value-xmin)/(xmax-xmin)*(bx1-bx0)
    for tick in np.arange(xmin,xmax+0.1,10.0):
        x=bgx(tick); d.line((x,by0,x,by1),fill=GRID,width=3)
        text(d,(x,by1+12),f"{tick:.0f}",28,anchor="mt")
    d.rectangle((bx0,by0,bx1,by1),outline=GRAY,width=3)
    if xmin <= 0 <= xmax: d.line((bgx(0),by0,bgx(0),by1),fill=INK,width=4)
    text(d,(55,1385),"(b) Rejected units on independent D_cert: comparator minus oracle best single",38)
    text(d,(55,1438),"Paired Bonferroni-adjusted percentile intervals; source identity is the bootstrap unit.",26,GRAY)

    def delta_label(value, x, y, color):
        right=value < xmax-7.0
        text(d,(x+14 if right else x-14,y),f"{value:+.1f}",22,color,anchor="lm" if right else "rm")

    for i,row in rejected.iterrows():
        y=by0+34+i*(by1-by0-68)/max(len(rejected)-1,1)
        equal_y=y-12; median_y=y+12
        d.line((bgx(row.ci_low_pp),equal_y,bgx(row.ci_high_pp),equal_y),fill=BLUE,width=6)
        equal_x=bgx(row.delta_frr_pp)
        d.ellipse((equal_x-8,equal_y-8,equal_x+8,equal_y+8),fill=BLUE)
        delta_label(float(row.delta_frr_pp),equal_x,equal_y-11,BLUE)
        d.line((bgx(row.median_ci_low_pp),median_y,bgx(row.median_ci_high_pp),median_y),fill="#8551a1",width=6)
        median_x=bgx(row.delta_median_admitted_frr_pp)
        d.rectangle((median_x-8,median_y-8,median_x+8,median_y+8),fill="#8551a1")
        delta_label(float(row.delta_median_admitted_frr_pp),median_x,median_y+11,"#8551a1")
        text(d,(bx0-18,y),row.cell,29,anchor="rm")
    text(d,((bx0+bx1)/2,by1+62),"ΔFRR (percentage points); positive favors oracle",34,anchor="mt")
    median_weight=float(rejected.median_admitted_weight.iloc[0])
    d.line((130,2078,195,2078),fill=BLUE,width=7); d.ellipse((153,2070,169,2086),fill=BLUE)
    text(d,(210,2059),"Equal fusion, w = 0.5",26,BLUE)
    d.line((630,2078,695,2078),fill="#8551a1",width=7); d.rectangle((653,2070,669,2086),fill="#8551a1")
    text(d,(710,2059),f"Global median admitted weight, (w={median_weight:.3f})",26,"#8551a1")
    text(d,(55,2140),"D_cert: ΔFRR = FRR_comparator − FRR_oracle-best-single; error bars are paired source-identity percentile bootstrap intervals.",25,GRAY)
    text(d,(55,2200),"Controlled synthetic diagnostics; not manuscript measurements.",32,RED)
    im.save(out/"figure2_chapter3_structural_admission.png",dpi=(300,300))


def _axes(draw, box, xmin, xmax, ymin, ymax, xlabel, title):
    x0,y0,x1,y1=box
    for tick in np.linspace(xmin,xmax,5):
        x=x0+(tick-xmin)/(xmax-xmin)*(x1-x0); draw.line((x,y0,x,y1),fill=GRID,width=2)
        text(draw,(x,y1+10),f"{tick:g}",23,anchor="mt")
    for tick in np.linspace(ymin,ymax,5):
        y=y1-(tick-ymin)/(ymax-ymin)*(y1-y0); draw.line((x0,y,x1,y),fill=GRID,width=2)
        tick_label = f"{tick:.0f}" if abs(tick) >= 10 else f"{tick:.2g}"
        text(draw,(x0-12,y),tick_label,23,anchor="rm")
    draw.rectangle(box,outline=GRAY,width=2); text(draw,(x0,y0-43),title,29)
    text(draw,((x0+x1)/2,y1+55),xlabel,26,anchor="mt")
    return lambda xs,ys:list(zip(x0+(np.asarray(xs)-xmin)/(xmax-xmin)*(x1-x0),y1-(np.asarray(ys)-ymin)/(ymax-ymin)*(y1-y0)))


def make_figure3(curves: pd.DataFrame, out: Path):
    im=Image.new("RGB",(1900,1080),"white"); d=ImageDraw.Draw(im)
    text(d,(55,28),"Figure 3 | Selective risk-coverage trade-offs",42)
    text(d,(55,86),"Synthetic D_thr sweep - real FF++ and external-baseline curves pending",28,RED)
    modes=[("full","Full structure-gated",BLUE),("dynamic_soft","Dynamic soft gate",RED),("fixed_monotone","Fixed monotone",GREEN),("hard_score","Hard score gate","#8551a1")]
    for panel,(risk,title) in enumerate((("frr_sel","(a) Selective FRR (%)"),("far_sel","(b) Empirical selective FAR (%)"))):
        valid=curves.loc[curves[risk].notna()]
        ymax=max(1.0,float(np.ceil(100*valid[risk].quantile(.98)*1.15)))
        box=(125+930*panel,250,875+930*panel,760)
        xy=_axes(d,box,0,100,0,ymax,"Minimum class-conditional coverage (%)",title)
        for mode,_,color in modes:
            typed=valid.loc[valid["mode"].eq(mode)].sort_values("min_coverage")
            pts=xy(100*typed.min_coverage,100*typed[risk]); d.line(pts,fill=color,width=4)
            for x,y in pts: d.ellipse((x-3,y-3,x+3,y+3),outline=color,width=2)
            frozen=typed.loc[np.isclose(typed.threshold_scale,1.0)]
            if len(frozen):
                x,y=xy(100*frozen.min_coverage,100*frozen[risk])[0]; d.rectangle((x-7,y-7,x+7,y+7),fill=color)
        if risk=="far_sel":
            target=xy([0,100],[1,1]); d.line(target,fill=GRAY,width=3)
            text(d,(box[2]-8,target[-1][1]-7),"1% target",22,GRAY,anchor="rs")
    for i,(_,name,color) in enumerate(modes):
        x=110+i*445; d.line((x,890,x+55,890),fill=color,width=5); text(d,(x+70,871),name,27)
    text(d,(55,982),"Squares mark the frozen boundary scale. D_cert is not used to generate these curves.",27,GRAY)
    text(d,(55,1025),"Controlled synthetic scores only; no named external baseline is claimed.",27,RED)
    im.save(out/"figure3_risk_coverage.png",dpi=(300,300))


def make_figure4(trace: pd.DataFrame, out: Path):
    im=Image.new("RGB",(1900,1280),"white"); d=ImageDraw.Draw(im)
    text(d,(55,25),"Figure 4 | Trajectory-level gating and sequential decision",42)
    text(d,(55,82),"Synthetic D_thr trajectory - real video trace pending",28,RED)
    x=trace.frame_idx.to_numpy(); panels=[
        ("(a) Degradation ID / normalized QP",trace.degradation.to_numpy(),np.where(trace.qp.eq(42),2.6,2.1),(-0.2,3.2)),
        ("(b) Standardized branch scores",trace.semantic_score.to_numpy(),trace.geometric_score.to_numpy(),None),
        ("(c) Candidate weight / consensus gate",trace.candidate_weight.to_numpy(),trace.gate.to_numpy(),(-0.1,1.1)),
        ("(d) Local / cumulative evidence",trace.local_evidence.to_numpy(),trace.cumulative_evidence.to_numpy(),None),
    ]
    for i,(title,a,b,ylim) in enumerate(panels):
        y0=190+i*250; box=(135,y0,1790,y0+165)
        low=min(float(np.min(a)),float(np.min(b))); high=max(float(np.max(a)),float(np.max(b)))
        if i==3:
            low=min(low,float(trace.lower_threshold.iloc[0])); high=max(high,float(trace.upper_threshold.iloc[0]))
        if ylim is not None: low,high=ylim
        margin=max((high-low)*.12,.15); low-=margin; high+=margin
        xy=_axes(d,box,0,max(int(x.max()),1),low,high,"Frame index" if i==3 else "",title)
        pa,pb=xy(x,a),xy(x,b); d.line(pa,fill=BLUE,width=4); d.line(pb,fill=RED,width=4)
        for px,py in pa: d.ellipse((px-4,py-4,px+4,py+4),fill=BLUE)
        for px,py in pb: d.ellipse((px-4,py-4,px+4,py+4),fill=RED)
        if i==3:
            for boundary in (trace.lower_threshold.iloc[0],trace.upper_threshold.iloc[0]): d.line(xy([0,x.max()],[boundary,boundary]),fill=GRAY,width=2)
        if i==3:
            stop=int(trace.stopping_time.iloc[0]); line=xy([stop,stop],[low,high]); d.line(line,fill="#8551a1",width=3)
            event="stop" if bool(trace.boundary_crossed.iloc[0]) else "horizon / abstain"
            text(d,(line[0][0]-8,y0+8),event,21,"#8551a1",anchor="ra")
        legends=[("Degradation ID","QP indicator"),("Semantic","Geometric"),("Candidate weight","Gate B_t"),("Local evidence","Cumulative evidence")][i]
        positions=[(1420,1590),(1420,1590),(1320,1640),(1320,1550)][i]
        text(d,(positions[0],y0-42),legends[0],23,BLUE); text(d,(positions[1],y0-42),legends[1],23,RED)
    text(d,(55,1208),"Evidence updates are zero when the consensus gate is inactive. Thresholds are frozen before D_cert.",27,GRAY)
    text(d,(55,1245),"All values shown are from the controlled synthetic run, not manuscript measurements.",27,RED)
    im.save(out/"figure4_trajectory_trace.png",dpi=(300,300))


def make_figure3_degradation_severity(
    table: pd.DataFrame,
    order_statistics: pd.DataFrame,
    out: Path,
    gamma: float = 0.10,
):
    """Render the two manuscript-critical degradation mechanism panels."""
    im=Image.new("RGB",(2200,1120),"white"); d=ImageDraw.Draw(im)
    text(d,(55,25),"Figure 3 | Weight drift and fixed-fusion Fisher loss",56)
    text(d,(55,94),"Controlled synthetic check - real FF++ results pending",36,RED)

    def axes(box,xmin,xmax,ymin,ymax,xticks,yticks,xlabel):
        x0,y0,x1,y1=box
        def xy(xs,ys):
            xs=np.asarray(xs,float); ys=np.asarray(ys,float)
            return list(zip(x0+(xs-xmin)/(xmax-xmin)*(x1-x0),y1-(ys-ymin)/(ymax-ymin)*(y1-y0)))
        for tick in xticks:
            x=xy([tick],[ymin])[0][0]; d.line((x,y0,x,y1),fill=GRID,width=2)
            text(d,(x,y1+12),f"{tick:g}",27,anchor="mt")
        for tick in yticks:
            y=xy([xmin],[tick])[0][1]; d.line((x0,y,x1,y),fill=GRID,width=3)
            text(d,(x0-15,y),f"{tick:.2f}" if ymax<=2 else f"{tick:.1f}",27,anchor="rm")
        d.rectangle(box,outline=GRAY,width=3)
        text(d,((x0+x1)/2,y1+58),xlabel,31,anchor="mt")
        return xy

    def vertical_label(value,size,x,center_y):
        font=f(size); scratch=ImageDraw.Draw(Image.new("RGB",(1,1)))
        bounds=scratch.textbbox((0,0),value,font=font)
        label=Image.new("RGBA",(bounds[2]+12,bounds[3]-bounds[1]+12),(255,255,255,0))
        ImageDraw.Draw(label).text((6,6-bounds[1]),value,font=font,fill=INK)
        rotated=label.rotate(90,expand=True)
        im.paste(rotated,(x,int(center_y-rotated.height/2)),rotated)

    def vertical_empirical_weight_label(x, center_y):
        """Draw Empirical Fisher-optimal weight (w-hat-star sub-lambda)."""
        size, script_size = 25, 17
        normal, italic, script = f(size), f(size, italic=True), f(script_size, italic=True)
        label=Image.new("RGBA",(720,80),(255,255,255,0)); ld=ImageDraw.Draw(label)
        cursor, baseline_y = 6.0, 25
        prefix="Empirical Fisher-optimal weight ("
        ld.text((cursor,baseline_y),prefix,font=normal,fill=INK)
        cursor += ld.textlength(prefix,font=normal)
        w_start=cursor
        ld.text((cursor,baseline_y),"w",font=italic,fill=INK)
        w_width=ld.textlength("w",font=italic)
        ld.line((w_start+1,baseline_y+1,w_start+w_width/2,baseline_y-4),fill=INK,width=2)
        ld.line((w_start+w_width/2,baseline_y-4,w_start+w_width-1,baseline_y+1),fill=INK,width=2)
        cursor += w_width
        script_x=cursor
        ld.text((script_x,baseline_y-9),"*",font=script,fill=INK)
        ld.text((script_x,baseline_y+17),"λ",font=script,fill=INK)
        cursor += max(ld.textlength("*",font=script),ld.textlength("λ",font=script)) + 2
        ld.text((cursor,baseline_y),")",font=normal,fill=INK)
        crop=label.crop(label.getbbox())
        rotated=crop.rotate(90,expand=True)
        im.paste(rotated,(x,int(center_y-rotated.height/2)),rotated)

    def empirical_fisher_loss_formula(x: int, y: int):
        """Draw Eq. (2) notation without relying on unsupported combining glyphs."""
        size, superscript_size = 21, 15
        font, superscript = f(size), f(superscript_size)

        def sequence_width(parts):
            width = 0.0
            for part in parts:
                if part == "FHAT":
                    width += d.textlength("F", font=font) + d.textlength("λ", font=superscript) + 2
                else:
                    width += d.textlength(part, font=font)
            return width

        def draw_sequence(parts, start_x, start_y):
            cursor = float(start_x)
            for part in parts:
                if part != "FHAT":
                    d.text((cursor,start_y),part,font=font,fill=GRAY)
                    cursor += d.textlength(part,font=font)
                    continue
                f_width = d.textlength("F",font=font)
                d.text((cursor,start_y),"F",font=font,fill=GRAY)
                # Explicit hat over F plus a superscript lambda: empirical F-hat^lambda.
                d.line((cursor+1,start_y+2,cursor+f_width/2,start_y-3),fill=GRAY,width=2)
                d.line((cursor+f_width/2,start_y-3,cursor+f_width-1,start_y+2),fill=GRAY,width=2)
                d.text((cursor+f_width,start_y-4),"λ",font=superscript,fill=GRAY)
                cursor += f_width + d.textlength("λ",font=superscript) + 2
            return cursor

        label = "R_Fisher = 100 ×"
        d.text((x,y+20),label,font=font,fill=GRAY)
        fraction_x = x + d.textlength(label,font=font) + 12
        numerator = ["FHAT","(w*) − ","FHAT","(w=0.5)"]
        denominator = ["FHAT","(w*)"]
        numerator_width = sequence_width(numerator)
        denominator_width = sequence_width(denominator)
        fraction_width = max(numerator_width,denominator_width) + 12
        draw_sequence(numerator,fraction_x+(fraction_width-numerator_width)/2,y)
        d.line((fraction_x,y+31,fraction_x+fraction_width,y+31),fill=GRAY,width=2)
        draw_sequence(denominator,fraction_x+(fraction_width-denominator_width)/2,y+34)

    left=(150,250,1000,700); right=(1260,250,2110,700)
    text(d,(left[0],180),"(a) Fisher-optimal weight drift",38)
    xy=axes(left,0,1,0,1,np.linspace(0,1,5),np.linspace(0,1,5),"Within-degradation normalized severity")
    for boundary,label in ((gamma,"gamma"),(1-gamma,"1 - gamma")):
        line=xy([0,1],[boundary,boundary]); d.line(line,fill=GRAY,width=4)
        text(d,(left[0]+12,line[0][1]-8),label,24,GRAY,anchor="ls")
    for name,color in (("H.264 compression",BLUE),("Gaussian blur",RED)):
        typed=table.loc[table.degradation.eq(name)].sort_values("normalized_severity")
        severity=typed.normalized_severity.to_numpy(float)
        points=xy(severity,typed.w_hat); d.line(points,fill=color,width=7)
        for (_,row),(x,y) in zip(typed.iterrows(),points):
            lo=xy([row.normalized_severity],[row.ci_low])[0][1]
            hi=xy([row.normalized_severity],[row.ci_high])[0][1]
            d.line((x,lo,x,hi),fill=color,width=5)
            d.line((x-10,lo,x+10,lo),fill=color,width=5); d.line((x-10,hi,x+10,hi),fill=color,width=5)
            d.ellipse((x-9,y-9,x+9,y+9),fill=color)
    vertical_empirical_weight_label(52,(left[1]+left[3])/2)

    text(d,(right[0],180),"(b) Relative Fisher loss of fixed fusion",38)
    h264=table.loc[table.degradation.eq("H.264 compression")].sort_values("severity")
    levels=h264.severity.to_numpy(float)
    ymax=max(5.0,float(np.ceil(h264.loss_ci_high.max()*1.15)))
    xy2=axes(right,levels.min(),levels.max(),0,ymax,levels,np.linspace(0,ymax,5),"H.264 QP")
    loss=xy2(levels,h264.fisher_loss_pct)
    d.line(loss,fill=RED,width=7)
    for (_,row),(x,y) in zip(h264.iterrows(),loss):
        lo=xy2([row.severity],[row.loss_ci_low])[0][1]
        hi=xy2([row.severity],[row.loss_ci_high])[0][1]
        d.line((x,lo,x,hi),fill=RED,width=5)
        d.line((x-10,lo,x+10,lo),fill=RED,width=5); d.line((x-10,hi,x+10,hi),fill=RED,width=5)
        d.ellipse((x-9,y-9,x+9,y+9),fill=RED)
    vertical_label("Relative empirical Fisher loss (%)",24,1110,(right[1]+right[3])/2)
    empirical_fisher_loss_formula(right[0]+20,right[1]+10)
    text(d,(right[2]-15,right[3]-52),f"QP42 point estimate: {float(h264.fisher_loss_pct.iloc[-1]):.2f}%",27,RED,anchor="ra")

    # Legends below the two axes.
    d.line((180,815,250,815),fill=BLUE,width=7); text(d,(270,793),"H.264 QP 23 → 42",28,BLUE)
    d.line((570,815,640,815),fill=RED,width=7); text(d,(660,793),"Blur sigma 0.5 → 2.5",28,RED)
    d.line((1340,815,1410,815),fill=RED,width=7); text(d,(1430,793),"Fixed w = 0.5 vs empirical optimum w*",27,RED)

    frr=order_statistics.loc[order_statistics.metric.eq("Selective FRR")].iloc[0]
    fisher=order_statistics.loc[order_statistics.metric.eq("Stopping-score Fisher separation")].iloc[0]
    stop=order_statistics.loc[order_statistics.metric.eq("Mean stopping time")].iloc[0]
    text(d,(55,885),"Panel (a): Error bars denote source-identity percentile bootstrap intervals.",27,GRAY)
    text(d,(55,930),f"Matched-order test (text only): Delta FRR {frr.delta_ordered_minus_permuted:+.2f} pp (p={frr.randomization_p_value:.3f}); Delta Fisher {fisher.delta_ordered_minus_permuted:+.3f} (p={fisher.randomization_p_value:.3f}); Delta stop {stop.delta_ordered_minus_permuted:+.3f} frames (p={stop.randomization_p_value:.3f}).",25,GRAY)
    text(d,(55,975),"Panel (b): relative fixed-fusion loss under the empirical Fisher criterion, with source-bootstrap 95% percentile intervals.",27,GRAY)
    text(d,(55,1035),"Controlled synthetic diagnostics; not manuscript measurements.",34,RED)
    im.save(out/"figure3_optimal_weight_drift.png",dpi=(300,300))

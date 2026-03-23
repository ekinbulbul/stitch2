import cv2
import os
import numpy as np
from skimage.morphology import skeletonize
from scipy.spatial.distance import cdist
from ultralytics import YOLO

# ─────────────────────────────────────────────────────────────
IMAGE_DIR  = "PNG_format-20260303T173252Z-1-001\\PNG_format\\PoC3_EU_LAC\\Good"
OUTPUT_DIR = "fikiryolo"

# YOLO model ayarları
MODEL_PATH = "stitch_three (1).pt"   # ← .pt dosyan
CONF       = 0.25    # güven eşiği — gerekirse düşür (0.1) veya yükselt
IOU        = 0.45    # NMS iou eşiği
MIN_AREA   = 500     # gürültü maskelerini elemek için min piksel alanı

# Alfa açısı: referans çizgiye (R→IP3) göre saat yönünde derece
ALPHA_DEG  = 30      # ← buradan değiştir
# ─────────────────────────────────────────────────────────────

COLORS    = {1:(0,0,255), 2:(255,0,0), 3:(255,0,255)}
COLOR_REF = (0, 255, 255)   # cyan — referans çizgi
COLOR_RAY = (0, 200, 255)   # turuncu — alfa ışını


# ══════════════════════════════════════════════════════════════
#  MODEL YÜKLEME
# ══════════════════════════════════════════════════════════════

def load_model(model_path):
    model = YOLO(model_path)
    print(f"✅ YOLO modeli yüklendi: {model_path}")
    return model


# ══════════════════════════════════════════════════════════════
#  YOLO TAHMİNİ → FEATS  (load_masks_from_txt'in yerini alır)
# ══════════════════════════════════════════════════════════════

def _build_feat(mask_bin):
    """
    Binary uint8 maske (0/1) → feats dict.
    Orijinal pipeline ile birebir aynı çıktı formatı.
    """
    skel  = skeletonize(mask_bin == 1).astype(np.uint8) * 255
    thick = cv2.dilate(skel, np.ones((3,3), np.uint8), iterations=1)

    cnts, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    lc = max(cnts, key=cv2.contourArea)
    M  = cv2.moments(lc)
    cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
    cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else 0
    _, _, bw, bh = cv2.boundingRect(lc)

    return {
        "mask"        : mask_bin,
        "skeleton_1px": skel,
        "skeleton"    : thick,
        "area"        : float(cv2.contourArea(lc)),
        "center"      : (cx, cy),
        "bbox_max_dim": max(bw, bh),
        "skel_len"    : int(np.sum(skel > 0)),
        "curve_length": _skel_len(skel),
    }


def load_masks_from_yolo(image_path, model, conf=CONF, iou=IOU, min_area=MIN_AREA):
    """
    YOLO segmentasyon modelini çalıştırır.
    Her instance için ayrı binary maske üretir → feats listesi döner.
    """
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"  ❌ Görüntü okunamadı: {image_path}")
        return []
    h, w = img_bgr.shape[:2]

    # YOLO inference — verbose=False: terminal spam olmasın
    results = model.predict(
        source  = image_path,
        conf    = conf,
        iou     = iou,
        verbose = False,
    )

    result = results[0]

    # Maske yoksa boş dön
    if result.masks is None:
        print("  ⚠️  YOLO hiç maske tahmin etmedi.")
        return []

    # result.masks.data → [N, H_mask, W_mask] tensor (0-1 float)
    # Orijinal görüntü boyutuna zaten ölçeklenmiş olarak geliyor:
    masks_tensor = result.masks.data.cpu().numpy()  # [N, H, W]

    feats = []
    for i, mask_float in enumerate(masks_tensor):
        # Orijinal boyuta resize (YOLO bazen küçük boyut verebilir)
        mask_resized = cv2.resize(mask_float, (w, h), interpolation=cv2.INTER_NEAREST)
        mask_bin     = (mask_resized > 0.5).astype(np.uint8)

        if mask_bin.sum() < min_area:
            continue   # çok küçük → gürültü, atla

        feat = _build_feat(mask_bin)
        if feat is not None:
            feats.append(feat)

    print(f"  YOLO → {len(feats)} instance bulundu "
          f"(conf={conf}, min_area={min_area})")
    return feats


# ══════════════════════════════════════════════════════════════
#  YARDIMCI FONKSİYONLAR (değişmedi)
# ══════════════════════════════════════════════════════════════

def _skel_len(s):
    s=(s>0).astype(np.uint8); ys,xs=np.where(s)
    if len(xs)==0: return 0.0
    tot=0.0; vis=np.zeros(s.shape,bool)
    for y,x in zip(ys,xs):
        vis[y,x]=True
        for dy in[-1,0,1]:
            for dx in[-1,0,1]:
                if dy==dx==0: continue
                ny,nx_=y+dy,x+dx
                if 0<=ny<s.shape[0] and 0<=nx_<s.shape[1]:
                    if s[ny,nx_] and not vis[ny,nx_]:
                        tot+=np.sqrt(dy*dy+dx*dx)
    return round(tot,1)


def get_skel_pts(skel_1px, sample=1000):
    ys,xs=np.where(skel_1px>0)
    if len(xs)==0: return None
    pts=np.column_stack([xs,ys]).astype(np.float32)
    if len(pts)>sample: pts=pts[np.linspace(0,len(pts)-1,sample,dtype=int)]
    return pts


def classify(feats):
    fil=[]
    feats.sort(key=lambda x:x["area"],reverse=True)
    for f in feats:
        ok=True
        for kf in fil:
            i=np.logical_and(f["mask"],kf["mask"]).sum()
            u=np.logical_or(f["mask"],kf["mask"]).sum()
            if u>0 and i/u>0.5: ok=False; break
        if ok: fil.append(f)
    fil.sort(key=lambda x:x["bbox_max_dim"],reverse=True)
    cls={}
    if len(fil)>=1: cls[1]=fil[0]
    rest=fil[1:]; rest.sort(key=lambda x:x["skel_len"],reverse=True)
    if len(rest)>=1: cls[2]=rest[0]
    if len(rest)>=2: cls[3]=rest[1]
    return cls


def find_end_threads(skeleton_1px):
    skel=(skeleton_1px>0).astype(np.uint8)
    kernel=np.array([[1,1,1],[1,10,1],[1,1,1]],dtype=np.float32)
    f=cv2.filter2D(skel,-1,kernel,borderType=cv2.BORDER_CONSTANT)
    pts=[]
    for y,x in zip(*np.where(f==11)): pts.append((int(x),int(y)))
    for y,x in zip(*np.where(f>=13)): pts.append((int(x),int(y)))
    return pts


def compute_end_length(skeleton_1px,end_pts,radius=60):
    if not end_pts: return 0.0
    ys,xs=np.where(skeleton_1px>0)
    if len(xs)==0: return 0.0
    sp=np.column_stack([xs,ys]).astype(np.float32)
    ends=np.array(end_pts,dtype=np.float32)
    D=cdist(sp,ends); near=sp[D.min(axis=1)<radius]
    if len(near)<2: return 0.0
    tot=0.0
    for i in range(1,len(near)):
        d=np.linalg.norm(near[i]-near[i-1])
        if d<15: tot+=d
    return round(tot,1)


def find_K1_intersections(skel_ip1, skel_ip2):
    p1=get_skel_pts(skel_ip1,1000)
    p2=get_skel_pts(skel_ip2,1000)
    if p1 is None or p2 is None: return None,None
    D=cdist(p1,p2); min_d=D.min(); thr=max(min_d*3.0,10.0)
    close=np.where(D<thr)
    if len(close[0])==0: return None,None
    mid_pts=((p1[close[0]]+p2[close[1]])/2.0).astype(np.float32)
    D_mid=cdist(mid_pts,mid_pts)
    im,jm=np.unravel_index(np.argmax(D_mid),D_mid.shape)
    c1=(int(round(mid_pts[im][0])),int(round(mid_pts[im][1])))
    c2=(int(round(mid_pts[jm][0])),int(round(mid_pts[jm][1])))
    return c1,c2


def scan_ray_dir(origin, dx, dy, masks_dict, max_dist=4000):
    ox,oy=float(origin[0]),float(origin[1])
    prevs={rid:None for rid in masks_dict}
    edges=[]
    for t in range(0,max_dist):
        px=int(round(ox+dx*t)); py=int(round(oy+dy*t))
        for rid,mask in masks_dict.items():
            H,W=mask.shape
            if not(0<=px<W and 0<=py<H): continue
            cur=mask[py,px]>0
            if prevs[rid] is not None and cur!=prevs[rid]:
                pt=(int(round(ox+dx*(t-0.5))),int(round(oy+dy*(t-0.5))))
                edges.append({'t':t,'rid':rid,
                              'type':'enter' if cur else 'exit','pt':pt})
            prevs[rid]=cur
        any_in=any(
            0<=int(round(ox+dx*t))<masks_dict[r].shape[1] and
            0<=int(round(oy+dy*t))<masks_dict[r].shape[0]
            for r in masks_dict)
        if not any_in: break
    edges.sort(key=lambda e:e['t'])
    letters='ABCDEFGHIJKLMNOP'
    for i,e in enumerate(edges):
        e['label']=letters[i] if i<len(letters) else str(i)
    return edges


def rotate_vec(dx, dy, angle_deg):
    rad=np.deg2rad(angle_deg)
    ndx= dx*np.cos(rad) + dy*np.sin(rad)
    ndy=-dx*np.sin(rad) + dy*np.cos(rad)
    return ndx, ndy


def draw_ip_label(img,cx,cy,rid,length,color):
    txt=f"IP{rid}: {length:.0f}px"
    (tw,th),_=cv2.getTextSize(txt,cv2.FONT_HERSHEY_SIMPLEX,0.9,2)
    lx,ly=cx-tw//2,cy-55
    cv2.rectangle(img,(lx-3,ly-th-3),(lx+tw+3,ly+3),(0,0,0),-1)
    cv2.putText(img,txt,(lx,ly),cv2.FONT_HERSHEY_SIMPLEX,0.9,color,2,cv2.LINE_AA)


# ══════════════════════════════════════════════════════════════
#  PROCESS
# ══════════════════════════════════════════════════════════════

def process_image(image_path, output_path, model):
    print(f"\n▶ {os.path.basename(image_path)}")
    img = cv2.imread(image_path)
    if img is None: return
    h, w = img.shape[:2]

    # ← BURASI: txt yerine YOLO tahmini
    feats = load_masks_from_yolo(image_path, model)

    if len(feats) < 2:
        print("  ⚠️  Yeterli instance bulunamadı (min 2 gerekli), atlanıyor.")
        return
    cls  = classify(feats)
    font = cv2.FONT_HERSHEY_SIMPLEX

    end_pts_map={}; net_lengths={}; end_lengths={}
    for rid,obj in cls.items():
        ep=find_end_threads(obj["skeleton_1px"])
        end_pts_map[rid]=ep
        el=compute_end_length(obj["skeleton_1px"],ep)
        end_lengths[rid]=el
        net_lengths[rid]=round(obj["curve_length"]-el,1)
        print(f"  IP{rid}: net={net_lengths[rid]:.0f}px")

    for rid,obj in cls.items():
        color=COLORS.get(rid,(200,200,200)); mb=obj["mask"]
        ov=img.copy(); ov[mb==1]=color
        cv2.addWeighted(ov,0.2,img,0.8,0,img)
        img[obj["skeleton"]>0]=(255,255,255)
        cx,cy=obj["center"]
        ts=cv2.getTextSize(f"{rid}",font,2.5,4)[0]
        cv2.putText(img,f"{rid}",(cx-ts[0]//2,cy+ts[1]//2),font,2.5,color,4,cv2.LINE_AA)
        draw_ip_label(img,cx,cy,rid,net_lengths[rid],color)
        if rid in [2,3]:
            for pt in end_pts_map[rid]:
                cv2.circle(img,pt,20,(0,255,255),4)
                cv2.putText(img,"End",(pt[0]+25,pt[1]),font,1,(0,255,255),2)

    if 1 not in cls or 2 not in cls:
        cv2.imwrite(output_path,img); return

    c1,c2=find_K1_intersections(cls[1]["skeleton_1px"],cls[2]["skeleton_1px"])
    if c1 is None:
        print("  K1: kesişim bulunamadı"); cv2.imwrite(output_path,img); return

    R     = c1 if c1[1] < c2[1] else c2
    other = c2 if c1[1] < c2[1] else c1

    k1=round(float(np.linalg.norm(np.array(c1,float)-np.array(c2,float))),1)
    print(f"  K1={k1}px  R={R}")

    cv2.line(img,c1,c2,(255,255,255),2,cv2.LINE_AA)
    cv2.circle(img,c1,10,(0,0,0),-1)
    cv2.circle(img,c2,10,(0,0,0),-1)
    mid_k1=((c1[0]+c2[0])//2+8,(c1[1]+c2[1])//2-8)
    txt=f"K1={k1:.1f}px"
    (tw,th),_=cv2.getTextSize(txt,font,0.85,2)
    cv2.rectangle(img,(mid_k1[0]-3,mid_k1[1]-th-3),(mid_k1[0]+tw+3,mid_k1[1]+3),(0,0,0),-1)
    cv2.putText(img,txt,mid_k1,font,0.85,(255,255,255),2,cv2.LINE_AA)

    if 3 not in cls:
        print("  IP3 bulunamadı"); cv2.imwrite(output_path,img); return

    ip3_center=cls[3]["center"]
    rx,ry=float(R[0]),float(R[1])
    ip3x,ip3y=float(ip3_center[0]),float(ip3_center[1])

    ref_dx=ip3x-rx; ref_dy=ip3y-ry
    ref_len=np.sqrt(ref_dx**2+ref_dy**2)
    if ref_len<1e-6: cv2.imwrite(output_path,img); return
    ref_dx/=ref_len; ref_dy/=ref_len

    cv2.line(img,R,ip3_center,COLOR_REF,2,cv2.LINE_AA)
    cv2.circle(img,R,8,COLOR_REF,-1)
    cv2.putText(img,"R",(R[0]+10,R[1]-10),font,0.8,COLOR_REF,2,cv2.LINE_AA)

    cv2.circle(img,ip3_center,12,COLORS[3],-1)
    cv2.circle(img,ip3_center,15,(255,255,255),2)
    cv2.putText(img,"IP3 M",(ip3_center[0]+15,ip3_center[1]-15),
                font,0.8,COLORS[3],2,cv2.LINE_AA)

    ray_dx,ray_dy=rotate_vec(ref_dx,ref_dy,ALPHA_DEG)
    Ox,Oy=float(ip3_center[0]),float(ip3_center[1])

    ex1=(int(round(Ox+ray_dx*1500)),int(round(Oy+ray_dy*1500)))
    ex2=(int(round(Ox-ray_dx*1500)),int(round(Oy-ray_dy*1500)))
    cv2.line(img,ex2,ex1,COLOR_RAY,1,cv2.LINE_AA)

    masks_to_scan={}
    if 1 in cls: masks_to_scan[1]=cls[1]["mask"]
    if 2 in cls: masks_to_scan[2]=cls[2]["mask"]
    if 3 in cls: masks_to_scan[3]=cls[3]["mask"]

    edges=scan_ray_dir((Ox,Oy),ray_dx,ray_dy,masks_to_scan)
    edges_sorted=sorted(edges,key=lambda x:x['t'])

    rid_colors={1:(100,200,255),2:(255,200,0),3:(220,100,255)}
    letters='ABCDEFGHIJKLMNOP'
    for i,e in enumerate(edges_sorted):
        pt=e['pt']
        clr=rid_colors.get(e['rid'],(200,200,200))
        lbl=letters[i] if i<len(letters) else str(i)
        e['disp_label']=lbl
        if e['type']=='enter':
            cv2.circle(img,pt,9,clr,-1)
        else:
            cv2.circle(img,pt,9,clr,2)
        cv2.circle(img,pt,12,(0,0,0),1)
        cv2.putText(img,lbl,(pt[0]+12,pt[1]-8),font,0.9,(0,0,0),4,cv2.LINE_AA)
        cv2.putText(img,lbl,(pt[0]+12,pt[1]-8),font,0.9,clr,2,cv2.LINE_AA)

    gap_colors=[(0,255,150),(0,150,255),(255,150,0)]
    gap_idx=0
    gaps=[]
    for i in range(len(edges_sorted)-1):
        e_cur =edges_sorted[i]
        e_next=edges_sorted[i+1]
        if e_cur['type']=='exit' and e_next['type']=='enter' and e_cur['rid']!=e_next['rid']:
            pa=e_cur['pt']; pb=e_next['pt']
            dist=round(float(np.linalg.norm(np.array(pa,float)-np.array(pb,float))),1)
            la=e_cur['disp_label']; lb=e_next['disp_label']
            clr=gap_colors[gap_idx % len(gap_colors)]
            gap_idx+=1
            cv2.line(img,pa,pb,clr,3,cv2.LINE_AA)
            mid=((pa[0]+pb[0])//2+8,(pa[1]+pb[1])//2-8)
            txt=f"{la}-{lb}: {dist}px"
            (tw,th),_=cv2.getTextSize(txt,font,0.8,2)
            cv2.rectangle(img,(mid[0]-3,mid[1]-th-3),(mid[0]+tw+3,mid[1]+3),(0,0,0),-1)
            cv2.putText(img,txt,mid,font,0.8,clr,2,cv2.LINE_AA)
            gaps.append((la,lb,dist))
            print(f"  Boşluk {la}→{lb}: {dist}px  (IP{e_cur['rid']} çıkış → IP{e_next['rid']} giriş)")

    panel_lines=[]
    for rid in sorted(cls.keys()):
        color=COLORS.get(rid,(200,200,200))
        panel_lines.append((f"IP{rid}: net={net_lengths.get(rid,0):.0f}px",color))
    panel_lines.append((f"Alfa: {ALPHA_DEG}°  R={R}  Merkez=IP3{ip3_center}",(200,200,200)))

    fs,pad=0.7,8
    lh=int(cv2.getTextSize("A",font,fs,2)[0][1]*2.2)
    ph=pad*2+lh*len(panel_lines); pw=540
    ov=img.copy(); cv2.rectangle(ov,(0,0),(pw,ph),(0,0,0),-1)
    cv2.addWeighted(ov,0.6,img,0.4,0,img)
    for i,(txt,color) in enumerate(panel_lines):
        cv2.putText(img,txt,(pad,pad+(i+1)*lh),font,fs,color,2,cv2.LINE_AA)

    img=np.clip(img,0,255).astype(np.uint8)
    cv2.imwrite(output_path,img)
    print(f"  ✅ {output_path}")


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Model bir kez yüklenir, tüm görüntülerde tekrar kullanılır
    model = load_model(MODEL_PATH)

    images = [f for f in os.listdir(IMAGE_DIR)
              if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    done = 0
    for name in images:
        out_path = os.path.join(OUTPUT_DIR, name)
        process_image(
            image_path  = os.path.join(IMAGE_DIR, name),
            output_path = out_path,
            model       = model,
        )
        done += 1

    print(f"\nTamamlandı: {done} görüntü.")


if __name__ == "__main__":
    main()
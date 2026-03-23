import cv2
import os
import numpy as np
from skimage.morphology import skeletonize
from scipy.spatial.distance import cdist

# ─────────────────────────────────────────────────────────────
IMAGE_DIR  = "C:\\Users\\ekin\\Desktop\\stitch\Good\\png"
LABEL_DIR  = "C:\\Users\\ekin\\Desktop\\stitch\\Ekinsu\\labels\\train"
OUTPUT_DIR = "C:\\Users\\ekin\\Desktop\\stitch\\out"


ALPHA_DEG = 40  # ← referans çizgiye (R→IP3) göre saat yönünde derece
# ─────────────────────────────────────────────────────────────

COLORS    = {1:(0,0,255), 2:(255,0,0), 3:(255,0,255)}
COLOR_REF = (0, 255, 255)
COLOR_RAY = (0, 200, 255)


def load_masks_from_txt(label_path, img_w, img_h):
    feats=[]
    with open(label_path,'r') as f: lines=f.readlines()
    for line in lines:
        parts=line.strip().split()
        if len(parts)<7: continue
        coords=list(map(float,parts[1:]))
        if len(coords)%2!=0: coords=coords[:-1]
        pts=(np.array(coords).reshape(-1,2)*np.array([img_w,img_h])).astype(np.int32)
        mask=np.zeros((img_h,img_w),dtype=np.uint8)
        cv2.fillPoly(mask,[pts],1)
        skel=skeletonize(mask==1).astype(np.uint8)*255
        thick=cv2.dilate(skel,np.ones((3,3),np.uint8),iterations=1)
        cnts,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not cnts: continue
        lc=max(cnts,key=cv2.contourArea)
        M=cv2.moments(lc)
        cx=int(M["m10"]/M["m00"]) if M["m00"]!=0 else 0
        cy=int(M["m01"]/M["m00"]) if M["m00"]!=0 else 0
        _,_,bw,bh=cv2.boundingRect(lc)
        feats.append({
            "mask":mask,"skeleton_1px":skel,"skeleton":thick,
            "area":float(cv2.contourArea(lc)),"center":(cx,cy),
            "bbox_max_dim":max(bw,bh),"skel_len":int(np.sum(skel>0)),
            "curve_length":_skel_len(skel),
        })
    return feats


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
    """
    IP1 ve IP2 eksen çizgilerinin kesiştiği noktalar.
    İki skeleton'un aynı piksel üzerinde olduğu yerler.
    Dilate ile yakın geçişleri de yakalar.
    """
    d1=cv2.dilate(skel_ip1,np.ones((5,5),np.uint8),iterations=1)
    d2=cv2.dilate(skel_ip2,np.ones((5,5),np.uint8),iterations=1)
    kesisim=np.logical_and(d1>0,d2>0).astype(np.uint8)

    ys,xs=np.where(kesisim>0)
    if len(xs)==0:
        print("  K1: kesişim bulunamadı"); return None,None

    pts=np.column_stack([xs,ys]).astype(np.float32)
    print(f"  K1: {len(pts)} kesişim pikseli")

    # En uzak iki nokta = iki kesişim bölgesi
    if len(pts)<2: return (int(pts[0][0]),int(pts[0][1])),None
    D=cdist(pts,pts)
    im,jm=np.unravel_index(np.argmax(D),D.shape)
    c1=(int(pts[im][0]),int(pts[im][1]))
    c2=(int(pts[jm][0]),int(pts[jm][1]))
    return c1,c2


def rotate_vec(dx, dy, angle_deg):
    """Saat yönünde döndür (ekran koordinatı)"""
    rad=np.deg2rad(angle_deg)
    ndx=dx*np.cos(rad)-dy*np.sin(rad)
    ndy=dx*np.sin(rad)+dy*np.cos(rad)
    return ndx,ndy


# ══════════════════════════════════════════════════════════════
#  IŞIN ÜZERİNDE SKELETON KESİŞİM NOKTASI BUL
# ══════════════════════════════════════════════════════════════

def ray_skeleton_hit(origin, dx, dy, skel_1px, max_dist=4000, radius=8):
    """
    Işın boyunca skeleton'a ilk çarpma noktasını döndürür.
    Skeleton noktalarının ışına en yakın olanı = kesişim.
    """
    ox,oy=float(origin[0]),float(origin[1])
    pts=get_skel_pts(skel_1px, sample=2000)
    if pts is None: return None

    best_t=max_dist; best_pt=None

    # Işın üzerinde örnekler al, her birine skeleton mesafesi bak
    for t in range(0, max_dist, 2):
        px=ox+dx*t; py=oy+dy*t
        H,W=skel_1px.shape
        if not(0<=int(px)<W and 0<=int(py)<H): break
        dists=np.sqrt((pts[:,0]-px)**2+(pts[:,1]-py)**2)
        if dists.min()<radius and t<best_t:
            best_t=t
            idx=np.argmin(dists)
            best_pt=(int(round(pts[idx][0])),int(round(pts[idx][1])))
            break

    return best_pt


# ══════════════════════════════════════════════════════════════
#  GÖRSELLEŞTİRME
# ══════════════════════════════════════════════════════════════

def draw_measurement(img,pa,pb,value,label,color,dot_r=8):
    if pa is None or pb is None: return
    cv2.line(img,pa,pb,color,3,cv2.LINE_AA)
    cv2.circle(img,pa,dot_r,color,-1)
    cv2.circle(img,pb,dot_r,color,-1)
    mid=((pa[0]+pb[0])//2+8,(pa[1]+pb[1])//2-8)
    txt=f"{label}={value:.1f}px"
    (tw,th),_=cv2.getTextSize(txt,cv2.FONT_HERSHEY_SIMPLEX,0.85,2)
    cv2.rectangle(img,(mid[0]-3,mid[1]-th-3),(mid[0]+tw+3,mid[1]+3),(0,0,0),-1)
    cv2.putText(img,txt,mid,cv2.FONT_HERSHEY_SIMPLEX,0.85,color,2,cv2.LINE_AA)


def draw_ip_label(img,cx,cy,rid,length,color):
    txt=f"IP{rid}: {length:.0f}px"
    (tw,th),_=cv2.getTextSize(txt,cv2.FONT_HERSHEY_SIMPLEX,0.9,2)
    lx,ly=cx-tw//2,cy-55
    cv2.rectangle(img,(lx-3,ly-th-3),(lx+tw+3,ly+3),(0,0,0),-1)
    cv2.putText(img,txt,(lx,ly),cv2.FONT_HERSHEY_SIMPLEX,0.9,color,2,cv2.LINE_AA)


# ══════════════════════════════════════════════════════════════
#  PROCESS
# ══════════════════════════════════════════════════════════════

def process_image(image_path,label_path,output_path):
    print(f"\n▶ {os.path.basename(image_path)}")
    img=cv2.imread(image_path)
    if img is None: return
    h,w=img.shape[:2]

    feats=load_masks_from_txt(label_path,w,h)
    if len(feats)<2: return
    cls=classify(feats)
    font=cv2.FONT_HERSHEY_SIMPLEX

    end_pts_map={}; net_lengths={}; end_lengths={}
    for rid,obj in cls.items():
        ep=find_end_threads(obj["skeleton_1px"])
        end_pts_map[rid]=ep
        el=compute_end_length(obj["skeleton_1px"],ep)
        end_lengths[rid]=el
        net_lengths[rid]=round(obj["curve_length"]-el,1)

    for rid,obj in cls.items():
        color=COLORS.get(rid,(200,200,200)); mb=obj["mask"]
        ov=img.copy(); ov[mb==1]=color
        cv2.addWeighted(ov,0.2,img,0.8,0,img)
        # Skeleton'u gerçek kalınlıkta çiz: her noktada dist_transform kadar yarıçaplı daire
        dist=cv2.distanceTransform(mb,cv2.DIST_L2,5)
        ys,xs=np.where(obj["skeleton_1px"]>0)
        for y,x in zip(ys,xs):
            r=max(1,int(round(dist[y,x])))
            cv2.circle(img,(int(x),int(y)),r,(255,255,255),-1)
        cx,cy=obj["center"]
        ts=cv2.getTextSize(f"{rid}",font,2.5,4)[0]
        cv2.putText(img,f"{rid}",(cx-ts[0]//2,cy+ts[1]//2),font,2.5,color,4,cv2.LINE_AA)
        draw_ip_label(img,cx,cy,rid,net_lengths[rid],color)
        if rid in [2,3]:
            for pt in end_pts_map[rid]:
                cv2.circle(img,pt,20,(0,255,255),4)
                cv2.putText(img,"End",(pt[0]+25,pt[1]),font,1,(0,255,255),2)

    if 1 not in cls or 2 not in cls or 3 not in cls:
        cv2.imwrite(output_path,img); return

    # K1 kesişim noktaları
    c1,c2=find_K1_intersections(cls[1]["skeleton_1px"],cls[2]["skeleton_1px"])
    if c1 is None:
        print("  K1: kesişim bulunamadı"); cv2.imwrite(output_path,img); return

    R = c1 if c1[1]<c2[1] else c2  # yukarıdaki nokta

    k1=round(float(np.linalg.norm(np.array(c1,float)-np.array(c2,float))),1)
    cv2.line(img,c1,c2,(255,255,255),2,cv2.LINE_AA)
    cv2.circle(img,c1,10,(0,0,0),-1)
    cv2.circle(img,c2,10,(0,0,0),-1)
    mid_k1=((c1[0]+c2[0])//2+8,(c1[1]+c2[1])//2-8)
    txt=f"K1={k1:.1f}px"
    (tw,th),_=cv2.getTextSize(txt,font,0.85,2)
    cv2.rectangle(img,(mid_k1[0]-3,mid_k1[1]-th-3),(mid_k1[0]+tw+3,mid_k1[1]+3),(0,0,0),-1)
    cv2.putText(img,txt,mid_k1,font,0.85,(255,255,255),2,cv2.LINE_AA)
    print(f"  K1={k1}px")

    # IP3 merkezi
    ip3_center=cls[3]["center"]
    rx,ry=float(R[0]),float(R[1])
    ip3x,ip3y=float(ip3_center[0]),float(ip3_center[1])

    # Referans yön: R → IP3
    ref_dx=ip3x-rx; ref_dy=ip3y-ry
    ref_len=np.sqrt(ref_dx**2+ref_dy**2)
    if ref_len<1e-6: cv2.imwrite(output_path,img); return
    ref_dx/=ref_len; ref_dy/=ref_len

    # Referans çizgi
    cv2.line(img,R,ip3_center,COLOR_REF,2,cv2.LINE_AA)
    cv2.circle(img,R,8,COLOR_REF,-1)
    cv2.putText(img,"R",(R[0]+10,R[1]-10),font,0.8,COLOR_REF,2,cv2.LINE_AA)
    cv2.circle(img,ip3_center,12,COLORS[3],-1)
    cv2.circle(img,ip3_center,15,(255,255,255),2)

    # Alfa ışını: IP3 merkezinden saat yönünde ALPHA_DEG
    # ref yön R→IP3, ters yönü (IP3→R) baz al ki ışın dışa gitsin
    ray_dx,ray_dy=rotate_vec(-ref_dx,-ref_dy,ALPHA_DEG)
    Ox,Oy=ip3x,ip3y

    # Işını çiz
    ex1=(int(round(Ox+ray_dx*1500)),int(round(Oy+ray_dy*1500)))
    ex2=(int(round(Ox-ray_dx*1500)),int(round(Oy-ray_dy*1500)))
    cv2.line(img,ex2,ex1,COLOR_RAY,1,cv2.LINE_AA)

    # ── Her skeleton'un ışınla kesişim noktasını bul (sadece ileri yön) ──
    hit_pts={}
    for rid,obj in cls.items():
        pt=ray_skeleton_hit((Ox,Oy),ray_dx,ray_dy,obj["skeleton_1px"])
        if pt is not None:
            hit_pts[rid]=pt
            color=COLORS.get(rid,(200,200,200))
            cv2.circle(img,pt,9,color,-1)
            cv2.circle(img,pt,12,(0,0,0),2)

    # ── Skeleton'lar arası mesafeleri ölç ──
    # t değerine göre sırala (ışın üzerindeki sıra)
    def t_on_ray(pt):
        vx=pt[0]-Ox; vy=pt[1]-Oy
        return vx*ray_dx+vy*ray_dy

    sorted_hits=sorted(hit_pts.items(), key=lambda x:t_on_ray(x[1]))

    gap_colors=[(0,255,150),(0,150,255),(255,150,0),(200,0,255)]
    for i in range(1,len(sorted_hits)):
        rid_a,pa=sorted_hits[i-1]
        rid_b,pb=sorted_hits[i]
        dist=round(float(np.linalg.norm(np.array(pa,float)-np.array(pb,float))),1)
        clr=gap_colors[(i-1)%len(gap_colors)]
        cv2.line(img,pa,pb,clr,3,cv2.LINE_AA)
        mid=((pa[0]+pb[0])//2+8,(pa[1]+pb[1])//2-8)
        txt=f"IP{rid_a}-IP{rid_b}: {dist}px"
        (tw,th),_=cv2.getTextSize(txt,font,0.8,2)
        cv2.rectangle(img,(mid[0]-3,mid[1]-th-3),(mid[0]+tw+3,mid[1]+3),(0,0,0),-1)
        cv2.putText(img,txt,mid,font,0.8,clr,2,cv2.LINE_AA)
        print(f"  IP{rid_a}-IP{rid_b}: {dist}px")

    # ── K3 ──
    # Yeşil: IP3 merkezi → K1 orta → uzatılmış
    # Kırmızı: K1 orta noktasından yeşile DİK → IP1 boşluğu = K3
    Mk1x=(c1[0]+c2[0])/2.0; Mk1y=(c1[1]+c2[1])/2.0
    grdx=Mk1x-ip3x; grdy=Mk1y-ip3y
    grlen=np.sqrt(grdx**2+grdy**2)
    if grlen>1e-6:
        grdx/=grlen; grdy/=grlen
        # Yeşil çizgi
        cv2.line(img,
            (int(round(ip3x+grdx*1500)),int(round(ip3y+grdy*1500))),
            (int(round(ip3x-grdx*1500)),int(round(ip3y-grdy*1500))),
            (0,255,0),1,cv2.LINE_AA)
        cv2.circle(img,(int(Mk1x),int(Mk1y)),7,(0,255,0),-1)

        # Dik yön
        ndx=-grdy; ndy=grdx
        # Dik eksenin başlangıç noktası: K1 ortasından yeşil yönde biraz ileriye
        # (K1 kesişim bölgesini geçmek için)
        offset=80  # px kadar ilerle
        K3ox=Mk1x+grdx*offset; K3oy=Mk1y+grdy*offset

        # Kırmızı dik çizgiyi yeni noktadan çiz
        cv2.line(img,
            (int(round(K3ox+ndx*600)),int(round(K3oy+ndy*600))),
            (int(round(K3ox-ndx*600)),int(round(K3oy-ndy*600))),
            (0,0,255),1,cv2.LINE_AA)

        # Dik eksen boyunca IP1 SKELETON'una çarpma noktalarını bul
        def scan_skel_hits(ox,oy,ddx,ddy,skel,md=3000,radius=6):
            pts=get_skel_pts(skel,2000)
            if pts is None: return []
            hits=[]; H,W=skel.shape
            for t in range(0,md,2):
                px=ox+ddx*t; py=oy+ddy*t
                if not(0<=int(px)<W and 0<=int(py)<H): break
                dists=np.sqrt((pts[:,0]-px)**2+(pts[:,1]-py)**2)
                if dists.min()<radius:
                    idx=np.argmin(dists)
                    pt=(int(round(pts[idx][0])),int(round(pts[idx][1])))
                    if not hits or np.linalg.norm(np.array(pt)-np.array(hits[-1]))>15:
                        hits.append(pt)
            return hits

        hits=[]
        for sign in [1,-1]:
            h=scan_skel_hits(K3ox,K3oy,sign*ndx,sign*ndy,cls[1]["skeleton_1px"])
            hits.extend(h)

        hits.sort(key=lambda p:(p[0]-K3ox)*ndx+(p[1]-K3oy)*ndy)
        print(f"  K3: {len(hits)} skeleton çarpma noktası")

        if len(hits)>=2:
            # En uzak makul iki nokta
            best_dist=0; pa=hits[0]; pb=hits[1]
            for i in range(len(hits)):
                for j in range(i+1,len(hits)):
                    d=np.linalg.norm(np.array(hits[i],float)-np.array(hits[j],float))
                    if d>best_dist and d<500:
                        best_dist=d; pa=hits[i]; pb=hits[j]
            dist=round(float(np.linalg.norm(np.array(pa,float)-np.array(pb,float))),1)
            cv2.line(img,pa,pb,(0,255,255),3,cv2.LINE_AA)
            cv2.circle(img,pa,8,(0,255,255),-1)
            cv2.circle(img,pb,8,(0,255,255),-1)
            mid=((pa[0]+pb[0])//2+8,(pa[1]+pb[1])//2-8)
            txt=f"K3={dist:.1f}px"
            (tw,th),_=cv2.getTextSize(txt,font,0.8,2)
            cv2.rectangle(img,(mid[0]-3,mid[1]-th-3),(mid[0]+tw+3,mid[1]+3),(0,0,0),-1)
            cv2.putText(img,txt,mid,font,0.8,(0,255,255),2,cv2.LINE_AA)
            print(f"  K3={dist}px")

    # Özet panel
    panel_lines=[]
    for rid in sorted(cls.keys()):
        color=COLORS.get(rid,(200,200,200))
        total=cls[rid]['curve_length']
        end=end_lengths.get(rid,0)
        net=net_lengths.get(rid,0)
        panel_lines.append((
            f"IP{rid}: toplam={total:.0f}px  end={end:.0f}px  net={net:.0f}px",
            color))
    panel_lines.append((f"Alfa: {ALPHA_DEG}°",(200,200,200)))
    fs,pad=0.7,8
    lh=int(cv2.getTextSize("A",font,fs,2)[0][1]*2.2)
    ph=pad*2+lh*len(panel_lines); pw=600
    ov=img.copy(); cv2.rectangle(ov,(0,0),(pw,ph),(0,0,0),-1)
    cv2.addWeighted(ov,0.6,img,0.4,0,img)
    for i,(txt,color) in enumerate(panel_lines):
        cv2.putText(img,txt,(pad,pad+(i+1)*lh),font,fs,color,2,cv2.LINE_AA)

    img=np.clip(img,0,255).astype(np.uint8)
    cv2.imwrite(output_path,img)
    print(f"  ✅ {output_path}")


def main():
    os.makedirs(OUTPUT_DIR,exist_ok=True)
    images=[f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.png','.jpg','.jpeg'))]
    done=0
    for name in images:
        base=os.path.splitext(name)[0]
        lpath=os.path.join(LABEL_DIR,base+".txt")
        if not os.path.exists(lpath): continue
        process_image(os.path.join(IMAGE_DIR,name),lpath,os.path.join(OUTPUT_DIR,name))
        done+=1
    print(f"\nTamamlandı: {done} görüntü.")

if __name__=="__main__":
    main()
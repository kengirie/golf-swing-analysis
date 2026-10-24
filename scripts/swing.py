"""ゴルフスイング診断 (2D動画 + MoveNet)
  python3 swing.py pose    VIDEO OUTDIR                     関節検出 -> OUTDIR/kp.npy
  python3 swing.py analyze VIDEO OUTDIR [--impact F] [--height CM] [--speed X]
  python3 swing.py compare DIR_A DIR_B OUTDIR               2本を比較 (A=基準, B=今回)
"""
import sys, os, json, argparse, cv2, numpy as np
from scipy.signal import savgol_filter

MODEL = os.environ.get('MOVENET', os.path.expanduser('~/movenet/onnx/movenet_singlepose_thunder_4.onnx'))
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
EDGES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
PHASES = ['アドレス', 'トップ', 'インパクト', 'フォロー', 'フィニッシュ']

# ---------------------------------------------------------------- 関節検出
def pose(video, out):
    import onnxruntime as ort
    sess = ort.InferenceSession(MODEL)
    cap = cv2.VideoCapture(video); W, H = int(cap.get(3)), int(cap.get(4))
    def infer(img, box):
        x0, y0, s = box
        pad = cv2.copyMakeBorder(img, H, H, W, W, cv2.BORDER_CONSTANT)
        crop = pad[int(y0) + H:int(y0 + s) + H, int(x0) + W:int(x0 + s) + W]
        crop = cv2.resize(crop, (256, 256))[:, :, ::-1].astype(np.int32)[None]
        k = sess.run(None, {'input': crop})[0][0, 0]
        return np.stack([x0 + k[:, 1] * s, y0 + k[:, 0] * s, k[:, 2]], 1)
    def box_from(kp):
        g = kp[kp[:, 2] > 0.2]
        if len(g) < 6:
            s = max(W, H); return ((W - s) / 2, (H - s) / 2, s)
        (x1, y1), (x2, y2) = g[:, :2].min(0), g[:, :2].max(0)
        s = max(max(x2 - x1, y2 - y1) * 1.6, 300)
        return ((x1 + x2 - s) / 2, (y1 + y2 - s) / 2, s)
    s = max(W, H); box = ((W - s) / 2, (H - s) / 2, s); res = []
    while True:
        ok, f = cap.read()
        if not ok: break
        kp = infer(f, box); kp = infer(f, box_from(kp)); res.append(kp); box = box_from(kp)
    os.makedirs(out, exist_ok=True); np.save(f'{out}/kp.npy', np.array(res))
    print(f'{len(res)} frames ({W}x{H}, {cap.get(5):.0f}fps)')

# ---------------------------------------------------------------- 解析本体
class Swing:
    def __init__(self, video, kpfile, impact=None, height=170):
        self.video = video
        cap = cv2.VideoCapture(video); self.fps = cap.get(5); self.W, self.H = int(cap.get(3)), int(cap.get(4))
        raw = np.load(kpfile); K = raw.copy()
        K[:, :, :2] = savgol_filter(raw[:, :, :2], 5, 2, axis=0)
        self.K = K; T = self.T = len(K); fps = self.fps
        m = lambda a, b: (K[:, a, :2] + K[:, b, :2]) / 2
        self.wrist, self.sho, self.hip = m(9, 10), m(5, 6), m(11, 12)
        hp = K[:, :5]; w = np.clip(hp[:, :, 2], .05, None)[:, :, None]
        self.head = (hp[:, :, :2] * w).sum(1) / w.sum(1)
        wr, sho, hip = self.wrist, self.sho, self.hip
        # --- 区切り検出: 「肩より上から腰の高さまで手が一気に下りる」最速の瞬間 = ダウンスイング
        vy = np.gradient(wr[:, 1]); okm = np.zeros(T, bool); a, b = int(3 * fps), int(fps)
        for i in range(a, T - b):
            okm[i] = (wr[i - a:i, 1] < sho[i - a:i, 1]).any() and \
                     (wr[i:i + b, 1] > hip[i:i + b, 1] - .3 * (hip[i, 1] - sho[i, 1])).any()
        peak = int(np.argmax(np.where(okm, vy, -np.inf)))
        hi = peak - a + int(np.argmin(wr[peak - a:peak, 1]))   # 手がいちばん高いコマ
        # トップ = 切り返し。手が最高点に達したあとも、クラブはまだ少し上がり続ける。
        # 手がはっきり下り始める(下向きの速さがピークの2割を超える)直前のコマをトップとする
        thr = .2 * vy[peak]
        top = next((i - 1 for i in range(hi + 1, peak + 1) if vy[i] > thr), hi)
        imp = peak + int(np.argmax(wr[peak:peak + b, 1])) if impact is None else impact
        spd = np.hypot(*np.gradient(wr, axis=0).T)
        # アドレス(始動) = トップから時間をさかのぼり、手がほぼ止まっている状態(3コマ続けて遅い)に戻ったところ。
        # 速さのしきい値は体の大きさ(肩と腰の距離)に比例させ、解像度や撮影距離に左右されないようにする
        from scipy.ndimage import uniform_filter1d
        spd = uniform_filter1d(np.hypot(*np.gradient(wr, axis=0).T), 3)
        thr_s = .012 * np.median(np.hypot(*(hip - sho).T))
        take = top
        while take > 3 and not (spd[take - 3:take] < thr_s).all(): take -= 1
        post = np.arange(imp + b, T - 1)
        fin = int(next((i for i in post if spd[i:i + int(1.5 * fps)].max() < 1.5), T - 1))
        fol = imp + int(np.argmax(wr[imp:fin, 1] < sho[imp:fin, 1])) if fin > imp else imp  # 手が肩の高さを越えた所
        self.ev = dict(zip(PHASES, [take, top, imp, fol, fin]))
        self.take, self.top, self.imp, self.fin = take, top, imp, fin
        # --- 撮影方向と向き
        A = take
        shw = abs(K[A, 5, 0] - K[A, 6, 0]); tor = abs(hip[A, 1] - sho[A, 1])
        self.view = 'face-on' if shw / tor > .45 else 'dtl'
        if self.view == 'dtl':   # 後方: 顔の向き = ボール側。右向きなら右打ち
            self.dir = 1 if self.head[A, 0] > hip[A, 0] else -1
            self.hand = 'right' if self.dir == 1 else 'left'
        else:                    # 正面: トップで手が行く方向の逆 = 目標側
            self.dir = 1 if wr[top, 0] < wr[A, 0] else -1   # トップで手が画面の-x側に行くなら、目標は+x側
            self.hand = 'right' if self.dir == 1 else 'left'
        leg = np.mean([np.hypot(*(K[A, p, :2] - K[A, q, :2])) for p, q in [(11, 13), (13, 15), (12, 14), (14, 16)]]) * 2
        self.pxcm = leg / (.491 * height)   # 脚の長さ ≒ 身長×0.491 (Drillisらの体節比)
        x = lambda v: v[:, 0] - v[:, 0][A]
        self.series = {
            '頭_上下cm': (self.head[A, 1] - self.head[:, 1]) / self.pxcm,
            '頭_前後cm' if self.view == 'dtl' else '頭_左右cm': self.dir * x(self.head) / self.pxcm,
        }
        if self.view == 'dtl':  # お尻ライン: 左右の股関節のうちボールから遠い方 (回転の影響を減らすため)
            rear = np.min(self.dir * K[:, [11, 12], 0], 1)
            self.series['お尻_前後cm'] = (rear - rear[A]) / self.pxcm
            self.rear_x = self.dir * rear[A]
        else:
            self.series['腰_左右cm'] = self.dir * x(hip) / self.pxcm
        if self.view == 'dtl':
            self.series['前傾角deg'] = np.degrees(np.arctan2(self.dir * (sho[:, 0] - hip[:, 0]), hip[:, 1] - sho[:, 1]))
            tk = (14, 12, 16) if self.hand == 'right' else (13, 11, 15)
            self.series['後ろ足ひざ角deg'] = self._ang(*tk)
        else:
            self.series['上体の傾きdeg'] = np.degrees(np.arctan2(-self.dir * (sho[:, 0] - hip[:, 0]), hip[:, 1] - sho[:, 1]))   # 目標と反対側への傾きが+
            le = (7, 5, 9) if self.hand == 'right' else (8, 6, 10)
            self.series['リード腕ひじ角deg'] = self._ang(*le)

    def _ang(self, j, a, b):
        K = self.K; u, v = K[:, a, :2] - K[:, j, :2], K[:, b, :2] - K[:, j, :2]
        return np.degrees(np.arccos(np.clip((u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)), -1, 1)))

    def metrics(self, speed=None):
        r = dict(撮影方向=self.view, 利き=self.hand, fps=self.fps,
                 フレーム={k: int(v) for k, v in self.ev.items()},
                 テンポ比=round((self.top - self.take) / max(1, self.imp - self.top), 2))
        if speed:  # スロー倍率が分かれば実時間
            r['バックスイング秒'] = round((self.top - self.take) / self.fps / speed, 3)
            r['ダウンスイング秒'] = round((self.imp - self.top) / self.fps / speed, 3)
        r['各局面'] = {p: {k: round(float(v[i]), 1) for k, v in self.series.items()} for p, i in self.ev.items()}
        return r

    # ---- 描画
    def frame(self, i):
        cap = cv2.VideoCapture(self.video); cap.set(cv2.CAP_PROP_POS_FRAMES, i); return cap.read()[1]

    def draw(self, img, i):
        K, A, o = self.K, self.take, img.copy()
        h0, s0 = self.hip[A].astype(int), self.sho[A].astype(int)
        cv2.line(o, tuple(h0), tuple(h0 + (s0 - h0) * 2), (255, 255, 255), 2, cv2.LINE_AA)
        rx = int(getattr(self, 'rear_x', h0[0])); cv2.line(o, (rx, 0), (rx, self.H), (0, 165, 255), 2, cv2.LINE_AA)
        cv2.circle(o, tuple(self.head[A].astype(int)), int(9 * self.pxcm), (255, 255, 255), 2, cv2.LINE_AA)
        if i > A:
            cv2.polylines(o, [self.wrist[A:min(i, self.fin) + 1].astype(np.int32)], False, (255, 0, 255), 3, cv2.LINE_AA)
        for a, b in EDGES:
            cv2.line(o, tuple(K[i, a, :2].astype(int)), tuple(K[i, b, :2].astype(int)), (0, 255, 0), 4, cv2.LINE_AA)
        cv2.line(o, tuple(self.hip[i].astype(int)), tuple(self.sho[i].astype(int)), (0, 0, 255), 4, cv2.LINE_AA)
        for p in K[i]: cv2.circle(o, tuple(p[:2].astype(int)), 5, (0, 255, 255), -1, cv2.LINE_AA)
        return o

    def crop(self):
        s = np.r_[self.take:self.fin + 1]; K = self.K
        x1, y1 = K[s, :, 0].min() - 120, K[s, :, 1].min() - 120
        x2, y2 = K[s, :, 0].max() + 120, K[s, :, 1].max() + 80
        return int(max(0, x1)), int(max(0, y1)), int(min(self.W, x2)), int(min(self.H, y2))

    def tile(self, name, i, extra=None, size=(420, 620)):
        x1, y1, x2, y2 = self.crop()
        img = self.draw(self.frame(i), i)[y1:y2, x1:x2]
        sc = min(size[0] / img.shape[1], size[1] / img.shape[0])
        img = cv2.resize(img, None, fx=sc, fy=sc)
        canvas = np.zeros((size[1], size[0], 3), np.uint8); canvas[:img.shape[0], :img.shape[1]] = img
        lines = [name] + [f'{k} {v:+.1f}' if 'cm' in k else f'{k} {v:.0f}' for k, v in (extra or {}).items()]
        return text(canvas, lines, 20)

def text(img, lines, size=24, y=10):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img[:, :, ::-1]); d = ImageDraw.Draw(im); f = ImageFont.truetype(FONT, size)
    for s in lines:
        d.text((10, y), s, font=f, fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0)); y += size + 6
    return np.array(im)[:, :, ::-1]

LEGEND = '白線=アドレスの前傾 / 白丸=アドレスの頭 / オレンジ線=アドレスのお尻 / 赤線=今の背骨 / 紫=手の軌道'

def analyze(a):
    S = Swing(a.video, f'{a.out}/kp.npy', a.impact, a.height); out = a.out
    M = S.metrics(a.speed); json.dump(M, open(f'{out}/metrics.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(M, ensure_ascii=False, indent=1))
    # 局面パネル
    row = np.hstack([S.tile(p, i, {k: v[i] for k, v in S.series.items()} if p != 'アドレス' else None) for p, i in S.ev.items()])
    cv2.imwrite(f'{out}/keyframes.jpg', np.vstack([row, text(np.full((44, row.shape[1], 3), 30, np.uint8), [LEGEND], 20, 8)]))
    # インパクト確認用 (検出位置の前後を並べる)
    tiles = []
    for d in range(-12, 13, 3):
        i = int(np.clip(S.imp + d, 0, S.T - 1)); f = S.frame(i)
        f = f[S.H // 4:]  # 下3/4 (ボールが写る範囲) を縮小
        tiles.append(text(cv2.resize(f, (int(f.shape[1] * 300 / f.shape[0]), 300)), [f'{i}' + (' ←検出' if d == 0 else '')], 18))
    cv2.imwrite(f'{out}/impact_check.jpg', np.hstack(tiles))
    # グラフ
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib import font_manager; font_manager.fontManager.addfont(FONT); plt.rcParams['font.family'] = 'Noto Sans CJK JP'
    r = np.r_[max(0, S.take - int(S.fps)):min(S.T, S.fin + int(S.fps))]; t = r / S.fps
    fig, ax = plt.subplots(len(S.series), 1, figsize=(10, 2.4 * len(S.series)), sharex=True)
    for axi, (k, v) in zip(ax, S.series.items()):
        axi.plot(t, v[r]); axi.axhline(v[S.take], ls='--', c='gray'); axi.set_title(k)
        for p, i in S.ev.items(): axi.axvline(i / S.fps, c='k', alpha=.3); axi.text(i / S.fps, axi.get_ylim()[1], p, fontsize=8, va='top')
    ax[-1].set_xlabel('動画上の時刻(秒)'); fig.tight_layout(); fig.savefig(f'{out}/graph.png', dpi=110)
    # 重ね描き動画
    x1, y1, x2, y2 = S.crop(); tmp = f'{out}/_t.mp4'
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), S.fps, ((x2 - x1) // 2 * 2, (y2 - y1) // 2 * 2))
    cap = cv2.VideoCapture(S.video); s0 = max(0, S.take - int(S.fps)); cap.set(cv2.CAP_PROP_POS_FRAMES, s0)
    for i in range(s0, min(S.T, S.fin + int(S.fps))):
        f = cap.read()[1]
        ph = 'アドレス' if i < S.take else 'バックスイング' if i < S.top else 'ダウンスイング' if i < S.imp else 'フォロー'
        lines = [ph] + [f'{k} {v[i]:+.1f}' for k, v in S.series.items()]
        vw.write(text(S.draw(f, i)[y1:y2, x1:x2], lines, 22)[:(y2 - y1) // 2 * 2, :(x2 - x1) // 2 * 2])
    vw.release()
    os.system(f'ffmpeg -v error -y -i {tmp} -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p {out}/overlay.mp4 && rm {tmp}')

def compare(a):
    A, B = [json.load(open(f'{d}/metrics.json')) for d in (a.a, a.b)]
    args = [json.load(open(f'{d}/args.json')) for d in (a.a, a.b)]
    SA, SB = [Swing(g['video'], f'{d}/kp.npy', g.get('impact'), g.get('height', 170)) for g, d in zip(args, (a.a, a.b))]
    os.makedirs(a.out, exist_ok=True)
    diff = {'テンポ比': [A['テンポ比'], B['テンポ比']]}
    for p in PHASES:
        for k in A['各局面'][p]:
            if k in B['各局面'][p]:
                diff[f'{p}/{k}'] = [A['各局面'][p][k], B['各局面'][p][k], round(B['各局面'][p][k] - A['各局面'][p][k], 1)]
    json.dump(diff, open(f'{a.out}/compare.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(diff, ensure_ascii=False, indent=1))
    rows = []
    for lab, S in (('基準', SA), ('今回', SB)):
        rows.append(np.hstack([S.tile(f'{lab} {p}', i, {k: v[i] for k, v in S.series.items()}) for p, i in S.ev.items()]))
    cv2.imwrite(f'{a.out}/compare.jpg', np.vstack(rows))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd')
    p = sp.add_parser('pose'); p.add_argument('video'); p.add_argument('out')
    p = sp.add_parser('analyze'); p.add_argument('video'); p.add_argument('out')
    p.add_argument('--impact', type=int); p.add_argument('--height', type=float, default=170); p.add_argument('--speed', type=float)
    p = sp.add_parser('compare'); p.add_argument('a'); p.add_argument('b'); p.add_argument('out')
    a = ap.parse_args()
    if a.cmd == 'pose': pose(a.video, a.out)
    elif a.cmd == 'analyze':
        json.dump(dict(video=os.path.abspath(a.video), impact=a.impact, height=a.height), open(f'{a.out}/args.json', 'w'))
        analyze(a)
    elif a.cmd == 'compare': compare(a)

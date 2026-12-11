# golf-swing-analysis

スマホで撮ったゴルフのスイング動画から関節を検出し、スイングを診断する AI エージェント向けのスキルです（SKILL.md 形式に対応したエージェントなら使えます。Claude 専用ではありません）。基準の動画（調子の良い日の自分など）との比較もできます。

関節の検出には MoveNet Thunder（Google の姿勢推定モデル。動画の各コマから肩・ひじ・腰など17か所の位置を推定する）を使います。

## できること

- 後方（飛球線の後ろ）または正面から撮った動画の診断
- テンポ比、頭やお尻の動き、前傾角、ひざの角度などの数値化
- 5つの局面（アドレス・トップ・インパクト・フォロー・フィニッシュ）の静止画、骨格を重ねた動画、時系列グラフの作成
- 2本の動画の比較
- md 形式の診断レポート

2D の動画なので、Xファクター（肩と腰のねじれの差）やクラブの軌道などは測りません。

## フォルダ構成

```
golf-swing-analysis/
├── SKILL.md          スキル本体（エージェントが読む手順書）
├── scripts/
│   └── swing.py      解析スクリプト
└── evals/            スキルのテスト（詳しくは evals/EVALS.md）
```

## 使い方

1. このフォルダを、お使いのエージェントのスキルとして追加する（Claude Code なら `~/.claude/skills/` など、各エージェントのスキル置き場に置く）。
2. スイング動画を渡して「スイングを分析して」などと頼む。比較したいときは2本渡して「前回と比べて」と頼む。

必要なライブラリやモデルは、スキルの手順に従ってエージェントが準備します。

## スクリプトを直接使う場合

```bash
pip install onnxruntime opencv-python-headless scipy matplotlib pillow
git clone -q --depth 1 --filter=blob:none --sparse https://github.com/Kazuhito00/MoveNet-Python-Example.git ~/movenet
cd ~/movenet && git sparse-checkout set onnx && cd -

python3 scripts/swing.py pose    swing.mov out/
python3 scripts/swing.py analyze swing.mov out/ --height 170 --speed 8
python3 scripts/swing.py compare base_out/ new_out/ cmp_out/
```

`--speed` はスロー倍率（iPhone のスロー 240fps を 30fps で書き出した動画なら 8）、`--height` は身長（cm）です。ffmpeg（動画変換のコマンド）と日本語フォント（Noto Sans CJK）も必要です。

## Evals（スキルのテスト）

以下のテストは Claude Code の評価コマンドを使う例です。他のエージェントでは `evals/` の prompt.md と graders/ を参考に、同様の確認を行ってください。

`evals/` に、スキルが正しく呼ばれるかと、手順どおりに結果を出すかを確かめるテストがあります。動画はリポジトリに含めていないので、`evals/videos/` に自分で置いてから実行してください（必要なファイル名は evals/videos/README.md）。

```bash
claude plugin eval . --allow-tools Write,Edit,Bash --scaffold --runs 1
```

Claude Code にログインしていれば API キーは不要で、プランの利用枠を使います。詳しくは [evals/EVALS.md](evals/EVALS.md) を見てください。

## 注意

- 診断結果は目安です。2D 動画のため、体の回転が前後・左右の値に混ざるなど、カメラの位置で見え方が変わります。
- 正面からの動画の解析は、実データでの検証がまだ十分ではありません。

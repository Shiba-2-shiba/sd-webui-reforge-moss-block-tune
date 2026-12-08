# reForge 向け MOSS Block Tune v0.1 実装仕様

## 決定事項
- 移植先：Shiba-2-shiba/sd-webui-reforge-moss-block-tune。reForge本体やAFM元リポを変更しない。
- **常時適用（static）のみ。SLG不使用。普段使う D・C・Image 3 を最初の候補にする。**
- 対象はネイティブ MOSS-Image（42ブロック）の参照画像なしの静止画T2I。K Row Balance、AFM本体、時間指定、Hires fix、img2img／Edit、XYZ Plotは初版外。
- この文書は実装前の仕様。ソースとプリセットを照合済み。拡張自体の動作・GPU計測は未実施。GitHubには未反映。

## 採用方式
純粋なプリセット計算と、reForge専用のジョブ接続を分離する。拡張の Script フックで、LoRA適用後のそのバッチのUNetパッチャーを受け取り、検証済みの重みラッパーをクローンだけに登録。チェックポイント、reForge本体、元のUNet、設定ファイルを書き換えない。ファイルを書き換えて別モデルを作る方式は、ON/OFFの容易さと安全な切り戻しを損なうので採らない。時間指定まで含む方式は、サンプラー進行・パスごとの状態・INT8経路の対照を別途検証してから検討する。

## UI
- txt2mediaの画像生成側に「MOSS Image Block Tune」。既定は無効、プリセット選択の既定はD。表示ラベルを変更しても保存IDは変えない。
- 推奨順：D、C、Image 3。残りの元プリセットとOFFは比較用として下に並べる案。OFFとチェック解除は同じ無適用経路。D/C/Image 3 の説明は「効果の候補」とし、どのモデルでも改善するとは表示しない。
- SLGが実効的に有効な場合は、**Block Tuneを適用せず、SLGを無効にして再試行するよう表示する。** SLGの値を自動変更しない。実効設定を読めない場合も安全側に倒す。

| 表示 | canonical ID | 移植する定義 |
|---|---|---|
| D | image_2_b34_41_strength_image3_mix050 | Image 2のQ/K/Vを保持。34–41のOとFFN-down強度だけImage 3と0.5補間 |
| C | image_2_global_v090 | Image 2のVを全42ブロックで0.90に上書き。Q/KとO/FFN-down強度は元どおり |
| Image 3 | image_3_individual_qkv_partial | 元JSONの観測値・補完値をそのまま使用。未観測を観測に見せない |

## プリセットとテンソル
- 元の基準JSON 3個と派生の値を固定コミットに照合。全10種類は residual、Head 1.0、0–41の順。q/k/v/strengthは0–2の有限の実数。boolを除外。重複、不足、未知IDを黙って補正しない。
- Dの34–41強度は順に 1.050 / 1.050 / 1.075 / 0.950 / 1.025 / 1.000 / 1.000 / 0.975。Dの当該区間のQ/K/Vは1.70/1.00/0.80。元実装と同じ丸め・経路を維持する。
- QKV分離と融合を区別。融合はMOSSのQ→K→V順の出力行を各幅で検査し、対応区間に倍率を掛ける。O、FFN-downにも元どおり適用。対応するbiasが実在するときだけ同じ倍率。Head、他の射影、テキストエンコーダーは対象外。全体係数を二重に掛けない。
- 派生が倍率1.0へ戻す箇所は元実装と同じラッパー経路を保持する。ただしOFFにはラッパーを追加しない。INT8コードを直接編集・再量子化しない。ホストがwrapperへ渡す重みが想定の浮動小数点であることを検証する。ラッパーが対象射影の量子化線形経路を変える可能性があり、速度・最大VRAMはOFFと分けて測る。

## reForgeへの接続と失敗時の扱い
1. 先にOFFなら何もせず返す。対応ネイティブパイプライン、MOSSクラス、42ブロック、対象射影、パッチャーAPI、実効レシピを検証。通常LoRA適用済みの重みを使う。Hook LoRA、競合する重み／オブジェクト置換、コンパイル／キャッシュ／マルチGPUなど未検証の組み合わせは適用しない。Hires・参照画像もジョブ単位で事前に判定し、初版では前段だけに部分適用しない。
2. native_pipelineのフックはUNet shift後、SLG等のレシピの前。既存UNetにSLG由来フラグが無いことはSLGオフの証拠にならない。対象版の実効レシピ解決結果と、その時点ですでに存在する競合を確認する。
3. 対象を全て検証した後にクローンを登録。失敗時は無変更。ラッパーだけの差でも、ホストの重み同一判定が誤って再利用しないことを確認する。ホストの新規バッチ初期化を使い、拡張はベースのFORGEオブジェクトや以後のバッチへ状態を持ち越さない。無条件にグローバルを上書きして「復元」しない。
4. フック自体が例外を捕捉するため、フック内のraiseを生成中断の保証にしない。適用拒否はreForgeの生成結果で確認できる通知とログに理由を出す。出力が生成される場合も、適用済みとは記録しない。予期しないエラーの後もOFF生成が復旧するか検証。
5. PNG Infoは適用済みのときだけ有効フラグとcanonical ID、static、可能ならプリセット規則リビジョンを保存。旧画像、未知ID、OFF、非対応、失敗で直前のON表示や適用済み値を再利用しない。PNG Infoからの復元は既知IDを許可し、元画像に項目がない場合は無効にする。UIだけでなく、PNG出力→読込→再生成、ルート経由の通知到達を確認する。

## 受入条件
- CPU：全10プリセットの42行・ID・SHA照合、D補間、Cの全体V、Image 3の補完、分離／融合の計算等価、形状異常の拒否、丸めとdtype、OFFで登録ゼロ。
- 固定reForgeソースとの接続：SLGの既定ONでは無適用、同じ生成条件で明示OFFなら適用、非MOSSは無適用、適用前エラーでは元パッチャー不変。連続バッチ、D→C→Image 3→OFF、失敗／中断後のOFF、LoRA有無の切替、PNG Infoの保存・復元を回帰確認。実reForge起動、UI操作、GPUはモックと区別して結果を報告する。
- Paperspace実機：既に生成できた INT8 ConvRot モデルと同じTE/VAE、sampler・scheduler・steps・CFG・解像度・seed、参照画像なし、Hiresなし、SLG OFF、batch size 1。普段使う数プロンプトで **OFF→OFF（自然なばらつきの確認）→D→C→Image 3→OFF**。PNGのファイルハッシュではなくデコード済み画素と目視で比較。再OFFは基準のばらつき以内。各ONの適用ログとPNG InfoのIDを照合。通常LoRAありは同一LoRAと強度で別系列。初回とウォーム時を分けて処理時間・ピークVRAMを記録。ComfyUI版との同一シードは参考にできるが、エンジンが異なるので画素一致は受入条件にしない。
- 既存のNotebook・依存関係への変更なし。別のテスト用起動で拡張フォルダーへ配置し、外して再起動すれば元に戻る。

## 版・出典・配布
- [AFMプリセット実装 181f227](https://github.com/Shiba-2-shiba/AFM_for_MossImage_experimental/blob/181f22755796ca08c660517f93b0f0f1e039a72b/afm/block_tune.py)、[JSON原本](https://github.com/Shiba-2-shiba/AFM_for_MossImage_experimental/tree/181f22755796ca08c660517f93b0f0f1e039a72b/afm/presets)。NOTICEには参照元とコミット、再利用した範囲を記載。元リポに明示ライセンスを確認できていないので、公表・第三者配布前に許諾と採用ライセンスを確認。モデル・reForge内部コード・添付全文は含めない。
- ユーザーの既動作Notebookの土台は [reForge c18909e](https://github.com/Panchovix/stable-diffusion-webui-reForge/commit/c18909ea662bd724515a23067184a1fbe1563a26)。現行の照合は [c87d376の初期値](https://github.com/Panchovix/stable-diffusion-webui-reForge/blob/c87d37673ff623ec4e4296e9ce9e6531c5d4e856/modules_forge/family_hints.py#L239-L250)、[処理順](https://github.com/Panchovix/stable-diffusion-webui-reForge/blob/c87d37673ff623ec4e4296e9ce9e6531c5d4e856/modules_forge/native_pipeline.py#L1427-L1435)、[例外処理](https://github.com/Panchovix/stable-diffusion-webui-reForge/blob/c87d37673ff623ec4e4296e9ce9e6531c5d4e856/modules/scripts.py#L992-L998)。初版では前者を優先して検証し、後者も別枠で記録する。任意のmainで動くとは表明しない。

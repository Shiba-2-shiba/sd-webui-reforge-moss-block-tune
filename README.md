# MOSS Image Block Tune for reForge

ネイティブ MOSS-Image の Block Tune を、reForgeで使うための拡張です。**常時適用のみ**。元のモデルファイル・reForge本体・Notebookや依存バージョンは変更しません。

## 初回の使い方

1. reForgeの `extensions` にこのリポジトリを配置して再起動します。このリポジトリが非公開の間は、アクセス権のあるGit認証を使ってください。
2. txt2mediaでネイティブ MOSS-Image を選び、参照画像なし・Hiresなしで使用します。SLGの手動操作は不要です。
3. 「MOSS Image Block Tune」を開き、「Block Tuneを有効化」にチェックします。機能は初期状態ではOFF、選択中のプリセットはDです。

**推奨の生成設定：** サンプラーは `ER SDE`、スケジューラーは `Simple` を選択してください。

| よく使うプリセット | 調整 |
|---|---|
| D | Image 2のQ/K/Vは維持し、34–41番のOとFFN-down強度をImage 3との中間にする |
| C | Image 2を基準に全体のVを0.90にする |
| Image 3 | 画像③のブロックごとの値と元実装の補完値を使う |

**Block Tuneが適用されるバッチだけ、reForge内蔵のSLGを自動でオフにします。** OFF・チェック解除・適用対象外では元のSLG設定に従います。reForge本体や既定設定を書き換えません。Block Tuneが実行されたPNGには `MOSS Block Tune SLG: Off` を記録します。OFFとONの比較では、reForgeの既定がSLG有効ならSLGの差も含まれます。

OFFまたはチェック解除ではラッパーを登録しません。未対応の条件ではBlock Tuneなしで画像が生成される場合があります。PNG Infoの `MOSS Block Tune Status` と生成ログを確認してください。適用済みIDは、ラッパーの実行確認後に記録されます。PNG Infoから設定を戻すとき、項目なし・未適用・未知プリセットは有効化しません。

```bash
cd stable-diffusion-webui-reForge/extensions
git clone https://github.com/Shiba-2-shiba/sd-webui-reforge-moss-block-tune.git
```

アンインストールは拡張を無効化するか、生成を止めて拡張フォルダーを外し、再起動します。拡張独自の追加パッケージはありません。

## 検証範囲

- ネイティブ42ブロックMOSSの分離・融合QKVを想定。参照画像、img2img、Hires fix、時間指定、SLGとの併用、Hook LoRA、競合パッチなどは対象外です。通常LoRAはホストが適用した後のクローンに処理します。
- INT8 ConvRotの量子化コードを変更・保存しません。ただし重みラッパーがある射影は量子化演算の高速経路から外れることがあり、OFFと速度・VRAMが同じとは限りません。
- 同じreForge内でモデル、TE、VAE、seed、sampler、scheduler、steps、CFG、サイズを固定し、**OFF → D → C → Image 3 → OFF**。まずバッチ1かつLoRAなし。次に同一の通常LoRAを有効にして比較してください。元の画素と再OFFを比較し、ON側はPNG InfoのIDを確認。初回とウォーム時の時間・VRAMは分けて記録します。reForgeとComfyUIの画素一致は要求しません。
- 両方の固定reForge版で、小型の合成MOSSと実際のModelPatcherを使って分離／融合QKVのOFF復帰と、合成INT8 ConvRot射影の倍率・量子化データ保持をCPU確認。ブラウザ、実モデルでのPaperspace GPU生成・VRAM測定は未実施。テストはPython標準 `unittest` を利用します。テンソルテストにはPyTorchが入った環境を使います。

```bash
python -m unittest discover -s tests -v
# 任意: reForgeの環境で、reForgeチェックアウトをPYTHONPATHに追加して実行
python tests/native_smoke.py --cpu
```

[初版仕様](docs/design.ja.md) · [プリセットの出典と配布上の注意](NOTICE.md)

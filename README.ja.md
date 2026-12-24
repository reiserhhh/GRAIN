# GRAIN：個人言語テクスチャ分析法

[Rust 版 CPU エンジン：導入、切り替え、性能比較](docs/GRAIN_NATIVE_ENGINE.md) · `python -m grain_core.native`

[測定ツール：集団内の位置、個人内変化、検出力と観測計画](docs/GRAIN_MEASUREMENT_POWER.md) · `grain_core.measurement`

**Group-Referenced Analysis of Individual Natural-Language Expression**<br>
**参照集団に基づく個人自然言語表現分析法**

[English](README.md) | **日本語** | [简体中文](README.zh.md)

**初めての方へ：[GRAIN 総合利用手引き](docs/GRAIN_USER_MANUAL_JA.md)。** 自分のコーパスの準備、参照集団の構築、新しい書き手の位置づけ、対話の解釈までを一つの実行例でたどれます。

[新しいツール：訂正後の応答と二視点分解の比較（日本語手引き）](docs/GRAIN_EVENT_AND_VIEW_INCREMENT_JA.md)。付属の二例はオフラインで実行できます。従来の因子得点と参照集団は変更していません。

[現行ツール一覧とオフライン実行例](docs/GRAIN_CURRENT_TOOLCHAIN.md)：原生・液態計分、[逐次読込の観測パネル](docs/GRAIN_EVIDENCE_PANEL.md)、[開放時系列の分析](docs/GRAIN_OPEN_STREAM_OPERATORS_G1_G6.md)、[校正付きの応答プロファイル](docs/GRAIN_RESPONSE_PROFILE.md)。参加・記録された行動・データの収集範囲を分け、指定した行動は機会を分母として扱います。

オプションツール：[元の GRAIN ノード地図で液態経路を追跡する（利用マニュアル）](docs/GRAIN_LIQUID_TOOL.md) · [Riccati-Möbius 精密流と動的軌跡境界（実務マニュアル）](docs/GRAIN_RICCATI_AND_INTERPERSONAL_UPDATE.md) · [2026-11 更新ノート](docs/RELEASE_NOTES_202611_LIQUID_RICCATI.md) · [理論補遺 V2（日本語）](docs/paper/GRAIN_LIQUID_RICCATI_SUPPLEMENT_JA_V2.md)。

GRAIN はテキストに基づく測定研究のための基盤分析法である。個人の自然言語
イベントを複数の粒度で観測される局所的な「粒」とみなし、明示した参照集団に
対する再現可能な分布、方向、条件応答、経路構造を分析する。それらが組織化
された多尺度パターンを**言語テクスチャ**と呼ぶ。GRAIN 自体は尺度ではなく、
現行コーパスが尺度になることも要求しない。将来のテキスト・アセスメントは、
独自の構成概念・母集団・妥当性・使用目的の証拠を備えた場合にのみ、この基盤
上に構築できる。

旧名称期の西瓜・皮モデルは方法の発展史として残る。話題と状況は単純に除去
すべき包装ではなく、条件選択と条件内応答も個人情報を運びうる。GRAIN はこの
知見を、一つの切片比喩に依存しない一般分析法へ拡張する。詳細は
[名称移行・互換方針](docs/GRAIN_NAMING_MIGRATION.md)を参照。
公開移行の範囲は [v1.1.0 リリースノート](docs/RELEASE_NOTES_V110.md)に記録する。
タグゲートの修正は [v1.1.1](docs/RELEASE_NOTES_V111.md)に記録する。

## 2026-11 更新：液態軌跡・Riccati-Möbius 精密流・理論補遺 V2

V1 理論稿および歴史的凍結記録を改変せずに、凍結液態軌跡ツール群（`grain_core.liquid_*`：[利用マニュアル](docs/GRAIN_LIQUID_TOOL.md)）および厳密連続時間・動的集合反転モジュール `grain_core.riccati_mobius`（[実務マニュアル](docs/GRAIN_RICCATI_AND_INTERPERSONAL_UPDATE.md)・[2026-11 更新ノート](docs/RELEASE_NOTES_202611_LIQUID_RICCATI.md)）を統合した：

- **制約付き Riccati-Möbius 流と二重経路エピソード保持**：`ConstrainedRiccatiCell` は不規則間隔下で `[-B, B]` 不変性、`dt = 0` 恒等性、時間分割半群整合性（実軌跡 108 本での 2 倍細分化誤差 `1.73e-18`〜`2.52e-18`、対 `ncps LTCCell` `30.68%`）および $O(\log T)$ 並列走査一致（`1.388e-17`）を保証し、`DualPathwayRiccatiObserver` は空白末の初期発話感度 `wall_first_at_end_median = 2.710e-4`（高速単一経路は `0.0`）を回復する。
- **多時点動的集合反転と遷移対比積層**：`estimate_cross_view_lag1_rates` と `solve_axis_trajectory_lp` は速度分離条件下で軌跡幅を `4.949 -> 0.1070`（`0.0216x`）へ縮小する一方、等減衰率反例（`3.8343`）および不適合入力の `None` 棄却を厳格に保持する。
- **三言語補遺 V2・Lean 4 形式検証・分離コホート検証**：[`理論補遺 V2（日本語）`](docs/paper/GRAIN_LIQUID_RICCATI_SUPPLEMENT_JA_V2.md)（[`English`](docs/paper/GRAIN_LIQUID_RICCATI_SUPPLEMENT_EN_V2.md) · [`中文`](docs/paper/GRAIN_LIQUID_RICCATI_SUPPLEMENT_ZH_V2.md) · [証拠出典表](docs/paper/GRAIN_LIQUID_RICCATI_EVIDENCE_PROVENANCE.md) · [ガードレール G13–G16](docs/AI_ANALYST_GUIDE.md)）は同伴 `project-persona` の Lean 4 検証済み `58` 定理（`sorryAx` ゼロ）と 4 つの独立公開コーパス検証（RealPersonaChat 対話後の複合評定 `B_full22` プール `R²=+0.3388`／パネル内 `ΔR²=+0.1306`／横断 `r=0.4031` 対 自己報告 `S_self28 R²=-0.0719`・質問紙 `0/252` FDR；ESConv 感情緩和ヌル `p>=0.309`；PSE-Database 保留 `r=+0.2831`；Bar-Anan `ΔR²=+0.0442/+0.0266`）を索引化する。いずれも臨床診断や完成尺度ではない。

## 現在の実行状況（2026-09-12）

ユーザーの承認により[先行研究の統合I0-I4](docs/GRAIN_PREDECESSOR_INTEGRATION_STAGE_V1.md)
を開始した。[第1回実行報告](reports/grain_vector_mechanisms/PREDECESSOR_INTEGRATION_REPORT_V1.md)
には624名の著者に対する8種類の参照手法、ラベルを用いない構造検証、標準的な
動的モデル・共有構造モデルの結果を記録した。[方法カード](docs/GRAIN_PREDECESSOR_METHOD_CARDS_V1.md)
で継承・適用上の変更・未解決事項を区別する。E5では類似度0.6が候補の選別に
機能しなかったため、統合より先に検出の較正を行う。原版SIMPAの否定ではない。
本段階は継続中。旧キューの再開、ロックボックス開封、MEPSによる学習は行わない。

## 承認前の計画記録（2026-09-12）

[科学的目標と研究計画V5](docs/GRAIN_SCIENTIFIC_TARGET_AND_RESEARCH_PROGRAM_V5.md)
と[追加4回のCodex/Claude討議記録](docs/GRAIN_BREAKTHROUGH_SEMINAR_SYNTHESIS_20260912.md)
を最初に読む。論文の目標は、パーソナリティ・行動傾向・心理状態の測定法を
開発するための再利用可能な方法論であり、単一尺度やLLM読出し器の完成ではない。
共通の構成手順から、異なる観測条件で解釈可能かつ妥当な測定例を作れるかを検証する。
心理指標と関連する個人×状況の応答構造を発見し、どの証拠や観測条件の変更が
測定を改善するかを事前に予測することを目指す。意味のある交互作用は保持する。
[文献・ツール資料](docs/GRAIN_BREAKTHROUGH_SOURCE_DOSSIER_20260912.md)では既存の
選択・交互作用IRT、意味的測定、数学的方法と比較した。GRAIN自体も初期段階で、
改良・再構築は研究目的の一部である。まずG0/G1で追加的貢献と機構モデルを検討し、
その結果から構成を決める。共通手順、構成概念の比較可能性、得点の等化は区別する。
V4以前は背景資料。目標についての合意は新規性の証明ではなく、実験は承認を待つ。

第79回/NEXT90の完了後、実行は停止中であり、NEXT91は未実施である。
今回は実験を追加せず、ユーザーの依頼に基づき全体像と完了条件を整理した。
[開発史と構成](docs/GRAIN_SYSTEM_RETROSPECTIVE_AND_ARCHITECTURE_20260911.md)、
[完了計画](docs/GRAIN_COMPLETION_PLAN_V1.md)、[文献比較](docs/GRAIN_COMPLETION_LITERATURE_MAP_V1.md)、
[Claude向け閲覧専用レビュー資料](docs/GRAIN_COMPLETION_REVIEW_PACKET_V1.md)
を参照。計画本文は中国語で、ユーザーの実行承認を待っている。
以下の過去の結果は保存しており、旧タスクの自動再開を意味しない。

## 過去の機能的経路の研究（2026-09-08）

[S5の学習器比較](reports/grain_vector_mechanisms/S5_STUDENT_REMAINDER_REPORT.md)と
[S6/S7の配置実験](reports/grain_vector_mechanisms/S7_ORBIT_RESPONSE_REPORT.md)が完了した。
コメントのベクトル平均を保存しても，デコーダーの判断は変化した。8名の著者では，
神経症傾向と確認希求の共通応答は，配置順序よりも分布への非線形応答に現れた
（r=.973）。これは内部介入の指標であり，人格予測の相関ではない。
[理論V3](docs/GRAIN_AGGREGATE_CONFIGURATION_THEORY_V3.md)で群平均と
曲率・共分散に基づく演算子を整理している。

[S0–S4の研究](reports/grain_vector_mechanisms/S0_S4_FUNCTIONAL_LOOP_REPORT.md)が完了した。
機能に基づく座標で学習した演算子は，新規24名のTF/N介入応答をr=.842/.871で再現した。
質問紙ラベルを学習に使わず，LLMの評定だけから学習したE5/PCA/Ridgeモデルは，
2328名の著者外検証でTF AUC=.717となり，同一テキストに対する教師モデルの.659を
上回った。一方，神経症傾向では同様の改善は得られなかった。介入応答の再現と
心理指標との関連は区別する。[理論改訂](docs/GRAIN_FUNCTIONAL_MECHANISM_THEORY_V2.md)は，
局所的機能，証拠の相互作用，特性ごとに残る情報を整理する。既に使用したD1資料での
探索的結果であり，公開スコアラーと過去のロックボックスは変更していない。

## 理論論文稿（2026-09-01）

完成した理論体系を，投稿誌に依存しない理論・方法論論文として
[英語](docs/paper/GRAIN_THEORY_MANUSCRIPT_EN_V1.md)，
[日本語](docs/paper/GRAIN_THEORY_MANUSCRIPT_JA_V1.md)，
[中国語](docs/paper/GRAIN_THEORY_MANUSCRIPT_ZH_V1.md)で整理した。
[三言語対応表](docs/paper/GRAIN_THEORY_MANUSCRIPT_CROSSWALK.md)は，節構成，
数式，専門用語，主張範囲を固定する。いずれの原稿も，GRAIN を妥当化済み尺度
または臨床用具とは主張しない。[証拠出典対応表](docs/paper/GRAIN_THEORY_EVIDENCE_PROVENANCE.md)
は，主要数値と一次分析報告の対応を記録する。

## 旧名称期の封印済みリリース (v0.2.1)

v0.2.1 とその識別子は旧名称のもとで封印された歴史的証拠であり、変更しない。
科学的な意味は現在の GRAIN 理論に従って解釈する。

- **V7 技術コア** — 観測演算子・参照集団で添字付けされた相対テキスト幾何、
  凍結幾何バンドル、拒否規則、多視点較正、不確実性および将来データ・ゲート。
  最高位の支持済み主張は
  `OPERATOR_INDEXED_RELATIVE_TEXT_GEOMETRY_WITHIN_DECLARED_DOMAIN`。
  人格、信頼性、臨床、普遍言語、市場予測の主張ではない。
- **手法** — `docs/THEORY.md`(皮モデル、3チャネル: choice / style /
  react)、`docs/RULEBOOK.md`(実験設計の拘束ルール。各ルールは実測された
  失敗に遡れる)、`docs/VALIDATION_PLAN.md`(P0–P5 反証フレームワーク)。
- **実施例** — `docs/WORKED_EXAMPLE_MANUAL.md`: PANDORA(Reddit)上での
  19構成概念バッテリー + 12選択軸の完全な監査済み構築記録。開発層アンカー
  性能(例: MBTI thinking-feeling ridge CV r = 0.346、Essays Big5 移送
  平均 r ~ 0.144 ——19個の解釈可能スコアから)とスコア解釈規則を含む。
- **監査記録** — `docs/CLAIMS_LEDGER.md`: 全主張のステータス、7回の
  敵対的監査ラウンド、撤回を含む。台帳が正式な記録であり、本文の記述は
  台帳ステータスを超えてはならない。
- **AI 運用標準** — `docs/AI_ANALYST_GUIDE.md`: 役割分離(scorer /
  builder / coder / auditor / interpreter / human)、固定プロンプト、
  ガードレール G1-G11(それぞれ実際に捕捉された失敗に遡れる)。
- **封印済み事前登録** — `docs/PREREGISTRATION.md`: 封印は本リポジトリの
  初期コミットハッシュ。**開封#1は 2026-07-07 に実行済み**(コミット固定
  スクリプト+敵対的事前監査): 事前登録の成功規則は**不合格**(BH-FDR
  q<.05 で 2/7、規則は ≥4/7 を要求)——全結果は
  `reports/suica_lockbox_opening_1.md` に無修正で記録。H2(一人称使用 →
  神経症傾向、r=+0.111, q=.002)と H6(政治/ニュース選択 → 開放性、
  r=+0.096, q=.006)はロックボックス級で確認された。残り開封 1 回。
  Essays 確認半分の**ラベル**は依然未開封(ただしその**本文**は
  2026-07-29..30 の V8 実テキスト実験で読了済みであり、「本文未接触の
  確認コホート」ではもはやない — `docs/V8_PUSH_REMEDIATION_20260803.md`
  項目 2)。
- **コード** — 新規コードは `grain_core/` と `grain_sim/` を使用する。
  `suica_core/`、`suica_sim/`、`run_suica_*` は凍結実験の互換識別子として
  保持する。制限付きコーパスなしで v0.2.1 のロックボックスを検証できる。

## 封印後の main の現在地 (2026-08-03)

> **更新 (2026-08-10) — 同一性の時代。** main は同一性理論(IDT、T1–T10+
> 付録A–V: `docs/SUICA_IDENTITY_THEORY_V1.md`)、その実証2線(M4-K 12脚 /
> M4-L 3脚)、完走した防御フェーズ(前向き封印→敵対検証・反証ゼロ→可搬
> ロックボックス→実テキスト統治 R-G1..G8→規則再生→**先測定で開封、3/5的中**)、
> 修復された水準法則を搭載。η床則は未見次元で3/3的中、taxometerは新セルを
> 誤差0.0042で読取(共に予測級へ昇格)。F2/F4/F5の帰属は日付付きノートで
> 訂正。統合地図は `docs/SUICA_V8_IDT_INTEGRATION.md`。常設規則1–24、
> 欠陥登記簿#1–#42。全てEXPLORATORY・合成・器具-世界法則——個人についての
> 主張は一切なし。

封印リリース v0.2.1 は不変のまま(CI が毎 push でタグツリーを別
ワークツリー検証)、main は 3 つの層で先へ進んでいる:

- **V8 統一理論体系** — `docs/SUICA_UNIFIED_THEORY_SYSTEM_V8.md`:
  型付き測定連鎖 (H,F)→B→X→Z→𝔄→𝔐→Θ→D と、3 出力型 V(個人ベクトル)/
  R(関係)/ P(集団場)の間の暗黙変換禁止。M3 のミクロ(イベント機構)–
  メゾ(複製関係幾何)–マクロ(集団関係場)層、M4 の条件多様体・機会生態・
  合成文法層。地図は `docs/SUICA_THEORY_ROUTE_INDEX.md`、理論論文ドラフトは
  `docs/V8_THEORY_PAPER.md`、実務マニュアルは `docs/V8_MANUAL.md`、
  開発史(日本語)は `docs/V8_DEVELOPMENT_REPORT_JA.md`。
- **M4-D/E/F 実験線(終結)** — 16 本の登録済み実験が複合ループ移送の壁を
  4 部に分解: 経路誤同定(二段構成で修復、フリップ 196→73、プール幾何
  .6519→.7605)、推定器の自傷(リッジ罰則バイアス。λ~1/n で教科書的
  n^(−1/2) スケーリングを回復)、対指標の共通モード性、発見目的関数の
  分散した世界固有オフセット(正式な未解決問題)。型付き R→V 橋は
  設計ヌル拒否 200/200 の完全記録付き。D3 パネル設計則: 規模だけの救済は
  約 10^14 倍のイベント予算を要し実行不可能——パネルの**構成**を変えねば
  ならない。台帳行 M4-D.1..M4-F1。
- **ガバナンス** — V8 投下は公開前に敵対的審査を受け、全指摘と処置が
  `docs/V8_PUSH_REMEDIATION_20260803.md` に記録されている。特に:
  PANDORA クロス尺度ブリッジの見出し値(element r=.498)は
  **POST_HOC_OPERATOR_SELECTED_EXPLORATORY**——同日先行 run のヌル
  (r=−.103)と選択順序を併記せずに引用してはならない。v0.3.0 での
  V8 数値ロックボックスが予定済み。

## クイックスタート(データ不要)

```bash
pip install -r requirements.txt
python -m grain_core.event_response examples/event_response.json
python -m grain_core.dual_view_increment examples/dual_view_increment.json
python -m pytest -q tests/test_event_and_view_increment.py tests/test_event_view_documentation.py tests/test_liquid_*.py tests/test_riccati_mobius.py tests/test_trilingual_theory_manuscript.py tests/test_trilingual_liquid_riccati_supplement.py
python -m pytest -q tests/test_suica.py          # 39件合格
python -m pytest -q -p no:cacheprovider          # 970件合格 (2026-08-03; v0.2.1 タグ時点 318)
python scripts/verify_grain_v021_lockbox.py       # 可搬 v0.2.1 封印検証
python scripts/run_grain_synthetic_ground_truth_v2.py   # P0: 推定機構
python scripts/run_grain_p0b_thin_cell_regime_v3.py     # P0-B: 薄セル
```

これらの合成ハーネスは、実データを一切使わずに、推定層全体を植え込み正解に
対して検証する。実施例を再現するには `docs/DATA_ACCESS.md` に従うこと
(本リポジトリはユーザーテキスト・ユーザーIDを一切含まない)。`results/` の
実行成果物は意図的に非追跡であり、それに依存するロック検査はクリーン
checkout では理由付き skip になる(追跡ファイルのハッシュ検査は常に実行)。

## 証拠状況の正直な要約

ホールドアウト級(T3)で確認済み: 選択軸の安定性(5/5 軸、縮小 0.027)、
発見された 15/15 構成概念の未見ユーザーでの確認、他人帰無の下での react
シグネチャ 2 構成概念。反証・撤退済み: 条件平均中心化(独立に3通り)、
感情語率の特性/機会状態測定としての使用、アテンション重みの測定証拠と
しての使用。確認的(T4、開封#1、2026-07-07): 事前登録の成功規則は
不合格(2/7)——一人称使用 → 神経症傾向と政治/ニュース選択 → 開放性の
2 関係のみロックボックス級で確認。スコープ: 英語、1プラットフォーム +
学生エッセイ。

V8 時代の追加事実(いずれも台帳が正典):

- 実テキストの直接予測はヌルが正直な結果(V8 不変スコアの Big5 直接予測
  r=−.005、ニュアンス比較対象未満)。強い見かけの数値には必ず格が付く。
- 著者識別 AUC は人格妥当性ではない——個人構造ゼロの合成世界でも著者
  AUC .864 が出ることを実証済み。
- 拒否は機能である: 型システム・比較ライセンス・サポート監査が
  「してはならない比較」を例外として送出する。設計ヌルでの誤受理は
  R→V 橋で 0/200。

## 来歴

非公開開発リポジトリ `project persona` のコミット
`154822a`, `05be394`, `cad83d5`, `c27727b`, `1c417fa`, `8447541`,
`5189168`, `b9f65a6`, `0650936`, `5485a02`
(+ `docs/FREEZE_NOTES.md` に記録された凍結コミット)から凍結。
ガイドに記録された builder/auditor プロトコルの下で AI 支援研究として
構築され、監査ラウンドの過半で実際のアーティファクトが捕捉・修正された——
監査記録そのものが手法の一部である。V8 時代の開発史と教訓は
`docs/V8_DEVELOPMENT_REPORT_JA.md` を参照。

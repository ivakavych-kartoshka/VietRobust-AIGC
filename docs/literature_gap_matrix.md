# Literature Gap Matrix — VietRobust-AIGC

> **Mục tiêu:** Rà soát có hệ thống **18 công trình trọng tâm (2023–2026)** về phát hiện văn bản do AI sinh ra (AI-Generated Text Detection — AGTD) trên cả tiếng Việt và quốc tế nhằm định vị chính xác khoảng trống nghiên cứu (*research gap*) trước khi chốt novelty và huấn luyện mô hình.

---

## 1. Bảng so sánh tổng hợp (18 Papers)

**Chú giải ký hiệu:**
* `✓` = Có đánh giá/thiết kế đầy đủ và có hệ thống
* `△` = Có một phần (hạn chế hoặc chưa tách bạch)
* `✗` = Không có

### Nhóm A — Các nghiên cứu & Benchmark tiếng Việt (4 papers)

| # | Paper (Venue / Year) | Language & Domain | Dataset / Scale | Controlled Orthographic Shift | Stylistic / Paraphrase Shift | Cross-Generator | Cross-Domain | FPR-Constrained (e.g., 1%) | Feature / Tokenizer Analysis |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **ViDetect** (UIT, arXiv 2024) | VI · Essays | 6,800 (3.4k Human / 3.4k AI) | ✗ | ✗ | △ (limited LLMs) | ✗ | ✗ | ✗ |
| 2 | **FAID / FAIDSet** (BKAI-HUST / MBZUAI, EACL 2025/2026) | VI + EN · Academic (Theses, Abstracts) | ~83k–84k (Human / AI / Collaborative) | ✗ | △ (AI-polished, AI-paraphrased) | ✓ (GPT-4o, Gemini, Llama, DeepSeek) | ✓ | ✗ (focus F1/Acc) | △ (LLM-family style clustering) |
| 3 | **VietBinoculars** (arXiv 2025) | VI · General / News / Essays | Zero-shot eval (PhoGPT-4B pair) | ✗ | ✗ | ✓ (zero-shot) | △ | △ (ROC-AUC) | △ (VI BPE vs multilingual tokenizer) |
| 4 | **ViAIGS** (UIT, 2025/2026) | VI · Social Media (FB, YT, VOZ) | 24,593 (4.9k Human / 19.7k AI) | △ (natural noise, not controlled) | △ (3-round paraphrase in creation) | ✓ (unseen Qwen2.5) | ✗ (social only) | △ (F1 @ 5% FPR) | ✗ |

### Nhóm B — Robustness, Adversarial Perturbation & Stylistic Shift (6 papers)

| # | Paper (Venue / Year) | Language & Domain | Dataset / Scale | Controlled Orthographic Shift | Stylistic / Paraphrase Shift | Cross-Generator | Cross-Domain | FPR-Constrained (e.g., 1%) | Feature / Tokenizer Analysis |
|---|---|---|---|---|---|---|---|---|---|
| 5 | **RADAR** (Hu et al., NeurIPS 2023) | EN · Multi-domain | WebText, XSum, Reddit, Wiki | ✗ | ✓ (Paraphrasing adversarial loop) | ✓ | ✓ | ✗ | ✗ |
| 6 | **DIPPER / Paraphrasing Evades Detectors** (Krishna et al., NeurIPS 2023) | EN · Multi-domain | Long-form essays, stories | ✗ | ✓ (Lexical + order diversity) | ✓ | △ | ✓ (TPR @ 1% FPR) | ✗ |
| 7 | **RAID** (Dugan et al., ACL 2024) | EN · 8 domains | ~6M+ generations, 11 LLMs, 12 attacks | ✓ (EN homoglyph, typo, whitespace) | ✓ (Paraphrase, synonym) | ✓ | ✓ | ✓ (TPR @ 5% FPR) | △ (Attack sensitivity) |
| 8 | **SCRN** (Huang et al., ACL 2024) | EN · 4 public datasets | Multi-domain adversarial eval | ✓ (EN char/word perturbations) | △ (Word substitution) | ✓ | ✓ | ✗ | ✗ |
| 9 | **OUTFOX** (Koike et al., AAAI 2024) | EN · Student Essays | 15,400 essay pairs | ✗ | ✓ (Adversarial LLM rewriting) | ✓ | ✗ | ✗ | ✗ |
| 10 | **StyloBench / StyloCheck** (ACL 2026) | EN · Literary & Blogs | Paired personalized imitations | ✗ | ✓ (Personalization & style mimicry) | ✓ | ✓ | △ | ✓ (**Feature-inversion trap**) |

### Nhóm C — Multilingual & Out-of-Distribution Benchmarks (3 papers)

| # | Paper (Venue / Year) | Language & Domain | Dataset / Scale | Controlled Orthographic Shift | Stylistic / Paraphrase Shift | Cross-Generator | Cross-Domain | FPR-Constrained (e.g., 1%) | Feature / Tokenizer Analysis |
|---|---|---|---|---|---|---|---|---|---|
| 11 | **MULTITuDE** (Macko et al., EMNLP 2023) | 11 languages (No VI) · News | ~74k samples, 8 LLMs | ✗ | ✗ | ✓ | ✗ (News) | △ (FPR analysis) | ✗ |
| 12 | **M4 / M4GT-Bench** (Wang et al., EACL/ACL 2024) | Multilingual (No VI) · 6+ domains | ~120k+ (Binary, Attribution, Mixed) | ✗ | △ (Mixed human-AI) | ✓ | ✓ | ✗ | ✗ |
| 13 | **MAGE** (Li et al., ACL 2024) | EN · 10 domains ("in the wild") | ~447k texts, 27 LLMs | ✗ | ✗ | ✓ | ✓ | ✗ | △ (OOD generalization) |

### Nhóm D — Zero-Shot, Statistical & Representation Detectors (5 papers)

| # | Paper (Venue / Year) | Language & Domain | Dataset / Scale | Controlled Orthographic Shift | Stylistic / Paraphrase Shift | Cross-Generator | Cross-Domain | FPR-Constrained (e.g., 1%) | Feature / Tokenizer Analysis |
|---|---|---|---|---|---|---|---|---|---|
| 14 | **DetectGPT** (Mitchell et al., ICML 2023) | EN · XSum, SQuAD, WritingPrompts | Zero-shot probability curvature | ✗ | ✗ | ✓ | ✓ | ✗ | △ (Log-prob curvature) |
| 15 | **Fast-DetectGPT** (Bao et al., ICLR 2024) | EN · Multi-domain | Zero-shot conditional curvature | ✗ | △ (Limited paraphrase) | ✓ | ✓ | △ (AUROC) | △ (Conditional curvature) |
| 16 | **Binoculars** (Hans et al., ICML 2024) | EN · Multi-domain | Zero-shot observer/performer | ✗ | △ (Memorization / edits) | ✓ | ✓ | ✓ (TPR @ **0.01% FPR**) | △ (Cross-perplexity) |
| 17 | **Ghostbuster** (Verma et al., NAACL 2024) | EN · Essays, News, Creative | Structured feature search | ✗ | △ (Prompt variation) | ✓ | ✓ | ✗ | ✓ (Unigram/LM log-prob features) |
| 18 | **DeTeCtive** (Guo et al., NeurIPS 2024) | EN · Multi-domain | Multi-level contrastive learning | ✗ | △ (Paraphrase test) | ✓ (TFIA) | ✓ | ✗ | △ (Style embedding space) |

---

## 2. Phân tích 4 Khoảng trống Nghiên cứu (Research Gaps)

Từ bảng 18 công trình trên, có **4 khoảng trống rất rõ ràng** mà chưa nghiên cứu nào giải quyết trọn vẹn:

1. **Gap 1 — Thiếu đánh giá *Controlled Orthographic vs. Stylistic Disentanglement* cho tiếng Việt:**
   * Các benchmark quốc tế lớn về adversarial robustness (**RAID**, **SCRN**, **StyloBench**) đều **chỉ tập trung vào tiếng Anh** và thiết kế nhiễu dựa trên đặc thù chữ viết tiếng Anh (homoglyph, typo bàn phím QWERTY, khoảng trắng từ).
   * Các benchmark tiếng Việt (**ViDetect**, **FAIDSet**, **ViAIGS**) hoặc chỉ dùng văn bản sạch/đồng sáng tác, hoặc chứa nhiễu tự nhiên không kiểm soát (như social media trong ViAIGS), nên **không thể tách bạch nhân quả** giữa việc detector sụp đổ do *biến đổi hình thức chữ viết tiếng Việt* (mất dấu thanh, lệch chuẩn NFC/NFD, lỗi tách âm tiết, teencode) với *biến đổi phong cách/paraphrase*.

2. **Gap 2 — Hiện tượng "Orthographic Shortcut" & "Tokenizer-Induced Collapse" đặc thù tiếng Việt chưa được kiểm chứng:**
   * Tiếng Việt có cấu trúc **âm tiết cách nhau bởi khoảng trắng** và **hệ thống dấu thanh/dấu mũ dày đặc**. Các detector tiếng Việt sử dụng hai họ tokenizer hoàn toàn khác nhau: *word-segmented BPE* (`PhoBERT` phụ thuộc `VnCoreNLP`/`pyvi`) và *syllable/subword SentencePiece* (`XLM-R`, `mDeBERTa-v3`, `ViDeBERTa`).
   * LLM tiếng Việt gần như luôn sinh văn bản đúng chính tả, chuẩn Unicode NFC và đầy đủ dấu. Điều này tạo ra nguy cơ detector học **đường tắt hình thức (orthographic shortcut)**: *đủ dấu + chuẩn chính tả → AI; thiếu dấu/teencode → Human*. Chưa có nghiên cứu nào đo lường trực tiếp mức độ **shortcut inversion** và **tokenizer fragmentation** giữa các kiến trúc detector tiếng Việt.

3. **Gap 3 — Đứt gãy Calibration tại ngưỡng FPR thấp (FPR = 1%) dưới Distribution Shift:**
   * Hầu hết các nghiên cứu tiếng Việt báo cáo Accuracy, Macro-F1 hoặc ROC-AUC (riêng ViAIGS báo cáo tại 5% FPR).
   * Trong ứng dụng thực tế (kiểm duyệt học thuật, chống tin giả), ngưỡng chấp nhận được là **FPR ≤ 1%**. Quan trọng hơn, một ngưỡng quyết định (threshold $\tau$) được hiệu chỉnh để đạt **FPR = 1% trên tập validation sạch** sẽ **trượt ngưỡng nghiêm trọng (threshold drift)** khi gặp văn bản bị biến đổi chính tả, chuyển domain (Essay → Social Media) hoặc gặp unseen generator — vấn đề chưa được audit có hệ thống ở tiếng Việt.

4. **Gap 4 — Thiếu kết nối giữa *Diagnostic Audit* và *Lightweight Shift Mitigation*:**
   * Thay vì xây dựng một kiến trúc phức tạp khó triển khai lại, chưa có đánh giá thực nghiệm xem một **pipeline tiền xử lý chuẩn hóa chính tả tiếng Việt (NFC + spacing + diacritic restoration) kết hợp post-hoc calibration (Temperature Scaling / Shift-Aware Thresholding)** có thể phục hồi bao nhiêu phần trăm độ tin cậy (TPR@1%FPR và ECE) cho các detector hiện có.

---

## 3. Khóa vị thế Novelty cho VietRobust-AIGC

> **Định vị cốt lõi (Core Thesis):**
> **VietRobust-AIGC** không chỉ là bản dịch của RAID hay StyloBench sang tiếng Việt. Đây là **nghiên cứu kiểm định độ bền có kiểm soát đầu tiên cho phát hiện văn bản AI tiếng Việt**, tập trung tách bạch tác động nhân quả của **biến đổi chính tả đặc thù tiếng Việt (Orthographic Shift)** so với **biến đổi phong cách (Stylistic Shift)**, đồng thời giải mã cơ chế **Orthographic Shortcut & Tokenizer-Induced Collapse** (so sánh trực tiếp *Word-Segmented BPE* vs. *Multilingual SentencePiece* vs. *Zero-Shot*) và độ ổn định của ngưỡng **FPR = 1%** dưới dịch chuyển phân phối đa chiều (cross-generator, cross-domain).

**Điểm khác biệt trực tiếp so với 3 công trình gần nhất:**
* So với **FAIDSet (EACL)**: FAIDSet tập trung vào *human-AI collaborative classification & model attribution* trên văn bản học thuật sạch; VietRobust-AIGC kiểm định *controlled orthographic/stylistic perturbations*, *FPR = 1% drift*, và *tokenizer/feature shortcut* xuyên suốt nhiều domain.
* So với **ViAIGS (UIT)**: ViAIGS cung cấp dữ liệu social media có nhiễu tự nhiên; VietRobust-AIGC tạo **biến đổi có kiểm soát từng yếu tố (controlled counterfactuals)** trên cùng văn bản gốc để đo tác động nhân quả và giải thích nguyên nhân thất bại.
* So với **StyloBench (ACL 2026)** & **RAID (ACL 2024)**: Mở rộng cơ chế phân tích từ tiếng Anh sang **ngôn ngữ đơn lập giàu thanh điệu (tonal, syllable-spaced, diacritic-rich)**, chứng minh những cơ chế thất bại không tồn tại trong tiếng Anh (diacritic shortcut, NFC/NFD asymmetry, word-segmenter collapse).

# Research Proposal & Experimental Protocol — VietRobust-AIGC

## 1. Proposed Title (Refined)
**VietRobust-AIGC: A Controlled Robustness and Calibration Audit of Vietnamese AI-Generated Text Detection under Orthographic, Stylistic, and Cross-Generator Shifts**

* **Target Venues (định vị thực tế):** ACL / EMNLP / EACL Findings, COLING, PACLIC, VLSP, hoặc tạp chí Q1/Q2 (ACM TALLIP, Computer Speech & Language).
* **Paper Type:** Benchmark & Diagnostic Audit Paper (kèm Lightweight Mitigation & Calibration Analysis).

---

## 2. Core Thesis & Contributions
Thay vì chỉ mở rộng một benchmark tiếng Anh sang tiếng Việt, bài báo chứng minh **4 đóng góp khoa học cụ thể**:
1. **Controlled Vietnamese Transformation Suite:** Bộ phép biến đổi có kiểm soát phân tách rõ **Orthographic Shifts đặc thù tiếng Việt** (bỏ dấu thanh, lỗi dấu thanh/Telex, chuẩn hóa Unicode NFC/NFD, nhiễu khoảng trắng âm tiết, teencode có kiểm soát) với **Stylistic Shifts** (paraphrasing, formal→informal, sentence restructuring, partial human editing).
2. **Orthographic Shortcut & Tokenizer-Induced Collapse Discovery:** Chứng minh thực nghiệm cách các kiến trúc tokenizer khác nhau ở tiếng Việt (**Word-Segmented BPE** như `PhoBERT` vs. **Multilingual SentencePiece** như `XLM-R` / `mDeBERTa-v3` vs. **Zero-Shot LM**) phản ứng trái ngược nhau trước cùng một biến đổi chính tả, và định lượng hiện tượng **shortcut inversion** (detector dựa vào độ sạch chính tả để gán nhãn AI).
3. **FPR-Constrained Reliability Audit (FPR = 1%):** Chứng minh sự đứt gãy của ngưỡng quyết định (threshold drift) và sai số hiệu chỉnh (ECE) khi chuyển từ dữ liệu sạch sang dữ liệu biến đổi, unseen generator và unseen domain.
4. **Lightweight Shift Mitigation Baseline:** Kiểm chứng hiệu quả phục hồi của **Vietnamese Orthographic Normalization + Post-hoc Calibration (Temperature Scaling)** so với huấn luyện bổ sung (adversarial/augmentation training) mà không cần mô hình nặng.

---

## 3. Research Questions (Finalized v2)

| RQ | Câu hỏi nghiên cứu | Phép đo / Bằng chứng trực tiếp |
|---|---|---|
| **RQ1** | How do controlled Vietnamese **orthographic** transformations versus **stylistic** transformations differentially degrade AI-text detector performance? | $\Delta\text{AUROC}$, $\Delta\text{Macro-F1}$, $\Delta\text{TPR@1\%FPR}$ trên từng transformation riêng lẻ và theo mức cường độ (intensity: 10%, 30%, 50%, 100%). |
| **RQ2** | How well do Vietnamese detectors generalize under **cross-generator** and **cross-domain** distribution shifts, and how do these shifts compound with linguistic transformations? | Cross-generator gap (unseen LLM family) & Cross-domain gap (Academic ↔ Essay ↔ Social). |
| **RQ3** | To what extent do detectors rely on **orthographic shortcuts** and **tokenizer-sensitive signals**, and do predictive linguistic features invert across transformation conditions? | Tokenization fertility / OOV shift (`PhoBERT` vs `XLM-R`/`mDeBERTa`), feature correlation & polarity flip (feature inversion), và counterfactual flip rate. |
| **RQ4** | How severely does a clean-calibrated **1% FPR threshold** drift under distribution shifts, and how much reliability can lightweight normalization and post-hoc calibration recover? | Realized FPR under shift (khi cố định $\tau_{\text{clean}}$ tại 1% FPR), TPR@1%FPR, ECE trước và sau mitigation. |

---

## 4. Transformation Taxonomy (Controlled & Leak-Free)

### A. Orthographic Transformations (Deterministic, Zero-API Cost, Áp dụng cho cả Human & AI)
Mỗi phép biến đổi hỗ trợ kiểm soát **cường độ $p \in \{0.1, 0.3, 0.5, 1.0\}$** và **random seed cố định** để tái lập 100%:

| ID | Phép biến đổi | Cơ chế đặc thù tiếng Việt | Giả thuyết kiểm chứng |
|---|---|---|---|
| `O1` | **Diacritic Removal** (`diacritic_drop`) | Xóa toàn bộ dấu thanh & dấu mũ ở tỷ lệ $p$ âm tiết (ví dụ: *"nghiên cứu"* → *"nghien cuu"*). | Kiểm tra trực tiếp **Diacritic Shortcut**: AI text mất dấu có bị lật sang Human không? |
| `O2` | **Tone / Typing Perturbation** (`tone_noise`) | Gây lỗi dấu thanh gần nhau (hỏi ↔ ngã, sắc ↔ nặng) hoặc lỗi vị trí đặt dấu thanh kiểu cũ/mới (*hoà* ↔ *hòa*). | Mô phỏng lỗi gõ tự nhiên của người Việt mà giữ nguyên ngữ nghĩa câu. |
| `O3` | **Unicode Form Shift** (`unicode_nfd`) | Chuyển đổi toàn văn bản từ chuẩn dựng sẵn **NFC** sang chuẩn tổ hợp **NFD** (cùng hiển thị trên màn hình, khác mã byte). | Kiểm chứng **Tokenizer Asymmetry**: `XLM-R` (có NFKC) có miễn nhiễm trong khi `PhoBERT`/word-segmenter sụp đổ không? |
| `O4` | **Syllable Spacing Noise** (`spacing_noise`) | Chèn/xóa khoảng trắng hoặc dùng zero-width space giữa các âm tiết với tỷ lệ $p$. | Tấn công trực tiếp vào ranh giới âm tiết & bộ tách từ tiếng Việt. |
| `O5` | **Controlled Teencode** (`teencode`) | Thay thế có từ điển kiểm soát các từ chức năng/phổ biến (*không → ko/khum, được → đc, người → ng, biết → bt...*) ở tỷ lệ $p$. | Tách riêng với `O1–O4` vì mang sắc thái xã hội (sociolinguistic cue). |

### B. Stylistic Transformations (LLM-based / Rule-assisted, Có kiểm soát Semantic Preservation)
> **Quy tắc chống nhiễu nhãn (Label Integrity Rule):**
> Các phép biến đổi dùng LLM viết lại (`S1–S3`) **chỉ áp dụng làm evasion attack lên AI-generated text** (đo False Negative / TPR drop), **KHÔNG** dùng LLM viết lại Human text rồi vẫn giữ nhãn Human (vì sẽ biến Human thành AI-edited). Riêng `S4` (Partial Human Editing / Mixing) được gắn nhãn và phân tích riêng.

| ID | Phép biến đổi | Mô tả | Kiểm soát chất lượng |
|---|---|---|---|
| `S1` | **Paraphrasing** | Diễn đạt lại văn bản AI giữ nguyên ý chính bằng một LLM khác họ generator gốc. | Bắt buộc lọc mẫu có `LaBSE cosine >= 0.80` + kiểm tra tay 50 mẫu. |
| `S2` | **Formal → Informal Register Shift** | Chuyển văn bản AI từ giọng học thuật/trang trọng sang giọng tự nhiên, đời thường tiếng Việt. | Giữ nguyên thông tin cốt lõi, thay đổi cấu trúc diễn đạt và đại từ nhân xưng. |
| `S3` | **Personalized Style Rewriting** | Viết lại văn bản AI theo một profile phong cách cho trước (lấy cảm hứng từ StyloBench, mở rộng sang tiếng Việt). | Đánh giá hiện tượng *feature inversion*. |
| `S4` | **Partial Editing Simulation** | Trộn/chỉnh sửa một tỷ lệ câu $r \in \{0.2, 0.4\}$ trong văn bản AI. | Phân tích ranh giới nhạy cảm của detector. |

---

## 5. Baselines & Hardware Plan (RTX 4060 8GB)

### Nhóm 1 — Fine-Tuned Encoders (Chạy trực tiếp trên RTX 4060 8GB)
* **`vinai/phobert-base-v2`** (Word-segmented BPE, `max_len=256`, bắt buộc word segmentation trước khi tokenize).
* **`xlm-roberta-base`** (Multilingual SentencePiece, chạy 2 chế độ `max_len=256` để so công bằng với PhoBERT và `max_len=512` để đánh giá lợi thế ngữ cảnh dài).
* **`microsoft/mdeberta-v3-base`** hoặc **`Fsoft-AIC/videberta-base`** (DeBERTa disentangled attention, SentencePiece).
* **Training recipe:** FP16 mixed precision, batch size 8 + grad accumulation 2 (effective BS=16), AdamW (`lr=2e-5`, warmup 10%, 3–5 epochs), **3 seeds** ở Pilot (`42, 102, 202`) → **5 seeds** cho bản final.

### Nhóm 2 — Zero-Shot / Statistical Baselines (Không fine-tune)
* **Likelihood / Perplexity & Rank / Log-Rank** (dùng model tiếng Việt nhỏ/vừa như `vinai/PhoGPT-4B` bản 4-bit hoặc `Qwen/Qwen2.5-1.5B` / `gpt2-vietnamese` vừa khít 8GB VRAM).
* **Fast-DetectGPT** (sampling curvature, chạy gọn với 1.5B–3B model 4-bit trên 8GB VRAM).
* **VietBinoculars** (cặp `PhoGPT-4B` observer/performer — chạy trên Kaggle/Colab T4 16GB hoặc 4-bit quantization nếu chạy local).
* **Pretrained Multilingual/Robust Detectors:** `RADAR` (checkpoint công khai, đánh giá zero-shot cross-lingual) và/hoặc `FAID` checkpoint.

### Nhóm 3 — Lightweight Mitigation (Cho RQ4)
* **M1 — Orthographic Canonicalization:** Chuẩn hóa Unicode NFC + khôi phục khoảng trắng + khôi phục dấu thanh trước khi đưa vào detector.
* **M2 — Post-hoc Calibration:** Temperature Scaling trên tập validation sạch (và so sánh với calibration có một lượng nhỏ shifted validation).
* **M3 — Selective Augmentation (Leave-One-Family-Out):** Train thêm với tập con orthographic perturbations, test trên **unseen** orthographic và stylistic perturbations để kiểm chứng khả năng tổng quát hóa thực sự (không học thuộc attack).

---

## 6. Evaluation Metrics & Statistical Rigor

* **Discrimination:** `AUROC`, `AUPRC`, `Macro-F1`.
* **Operational Reliability (Trọng tâm RQ4):**
  * `TPR @ 1% FPR` (tính trên đường ROC của chính tập test đó — *oracle threshold*).
  * `Realized FPR @ Clean-1%-Threshold` và `Realized TPR @ Clean-1%-Threshold` (cố định ngưỡng $\tau_{\text{clean}}$ tìm được trên validation sạch, áp lên dữ liệu shifted — đo trực tiếp **threshold drift**).
  * `ECE` (Expected Calibration Error, 15 bins) và `Brier Score`.
* **Robustness Summary:**
  * `ASR` (Attack Success Rate / Flip Rate trên các mẫu AI vốn bị phát hiện đúng ở bản sạch).
  * `Robustness Degradation` ($\Delta\text{AUROC}$, $\Delta\text{TPR@1\%FPR}$).
* **Statistical Validation:**
  * Báo cáo `mean ± std` qua 3–5 seeds.
  * **95% Bootstrap Confidence Intervals** (1,000 resamples ở mức document).
  * **Paired Bootstrap / McNemar's test** khi so sánh hai detector trên cùng tập test, kèm **effect size** (Cohen's $d$ hoặc Cliff's $\delta$).

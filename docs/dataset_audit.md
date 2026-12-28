# Dataset Audit & Pilot Strategy — VietRobust-AIGC

> **Mục tiêu:** Đánh giá khả năng tiếp cận, cấu trúc, giấy phép và rủi ro rò rỉ dữ liệu (*data leakage*) của các bộ dữ liệu phát hiện văn bản AI tiếng Việt hiện có, từ đó thiết kế **Pilot Dataset (3,000–5,000 văn bản gốc)** hiệu quả nhất mà không tốn công thu thập lại từ đầu.

---

## 1. Kiểm định các nguồn dữ liệu tiếng Việt hiện có

| Dataset | Nguồn / Truy cập | Quy mô (VI) | Domain | Generators | Labels | Giấy phép | Trạng thái cho Pilot |
|---|---|---|---|---|---|---|---|
| **FAIDSet** (`ngocminhta/FAIDSet`) | Hugging Face (Public) | Phần VI trong ~83.3k mẫu (VI + EN) | Academic (`thesis`, `abstract`) | GPT-4/4o, Gemini 2.x, Llama 3.x, DeepSeek V3/R1 | Human / AI / Collaborative | **MIT** | **Nguồn lõi #1 (Dùng ngay)** |
| **ViDetect** (`DanQuang/ViDetect-Dataset`) | GitHub (Code public; data chờ tác giả mở) | 6,800 (3.4k Human / 3.4k AI) | Student Essays | GPT-3.5 / GPT-4 (legacy) | Binary (Human / AI) | Academic (request) | **Đã kiểm tra repo: chỉ có code, chưa mở data** |
| **ViAIGS** (UIT, PACLIC 40) | Chưa public rộng rãi (cần liên hệ UIT NLP / chờ release) | 24,593 (4.9k Human / 19.7k AI) | Social Media (FB, YT, VOZ) | GPT-5.4-mini, DeepSeek-v3.1, Aya-23, Gemma-2, Sailor-2 | Binary (Human / AI) | Academic (request) | **Dự phòng / Request tác giả** |

### Lưu ý quan trọng khi Audit từng bộ:
1. **FAIDSet:**
   * **Ưu điểm lớn:** Đã có sẵn metadata cực sạch (`text`, `label`, `language`, `domain`, `generator`, `split`) và bao phủ nhiều họ LLM hiện đại (GPT, Gemini, DeepSeek, Llama).
   * **Cách lọc cho VietRobust-AIGC:** Chỉ lấy `language == "vi"` và hai nhãn thuần `Human` + `AI` cho trục thí nghiệm chính (giữ riêng `Collaborative` cho phân tích phụ). Tận dụng `generator` để thiết kế **Cross-Generator Split** (ví dụ: Train trên `{GPT, Llama}`, Test unseen trên `{Gemini, DeepSeek}` hoặc ngược lại).
2. **ViDetect:**
   * **Ưu điểm lớn:** Văn phong bài luận học sinh/sinh viên (khác biệt rõ với abstract/luận văn trong FAIDSet), rất tốt cho **Cross-Domain Evaluation** (Academic ↔ Essay).
   * **Cảnh báo:** Cần kiểm tra trùng lặp văn bản (*near-duplicate*) và phân bố độ dài (nhiều bài luận có độ dài khác hẳn abstract).
3. **ViAIGS (và phương án thay thế cho Social Media domain):**
   * Vì ViAIGS vừa công bố tại PACLIC 40 và có thể chưa mở link tải ngay, trong Phase 1 Pilot **không bị chặn bởi ViAIGS**:
     * **Phương án A:** Gửi email học thuật xin truy cập bộ ViAIGS từ nhóm UIT NLP.
     * **Phương án B (chủ động 100%):** Dùng văn bản Human tiếng Việt mạng xã hội trước năm 2022 (ví dụ tập con sạch từ UIT-VSFC / ViHSD / bình luận báo chí pre-2022) + sinh văn bản AI tương ứng trên cùng chủ đề bằng Qwen2.5/Gemini/DeepSeek (500–1,000 cặp) để kiểm thử **Cross-Domain (Formal → Informal Social)**.

---

## 2. Quy chuẩn Schema Thống nhất (`Unified Manifest`)

Mọi mẫu dữ liệu sau khi audit và chuẩn hóa sẽ được lưu ở định dạng `.jsonl` với schema thống nhất:

```json
{
  "doc_id": "faid_vi_000123",
  "source_group_id": "src_000123",
  "text": "...",
  "label": 1,
  "label_name": "ai",
  "source_dataset": "faidset",
  "domain": "abstract",
  "generator": "deepseek",
  "char_len": 1120,
  "syllable_len": 235,
  "unicode_form": "NFC",
  "split": "train"
}
```

### Quy tắc chống Data Leakage (Bắt buộc)
1. **Source-Group Splitting:** Tất cả các biến thể (*transformed versions*) và cặp văn bản (*paired human/AI* cùng chủ đề/prompt) phải có chung `source_group_id` và **tuyệt đối nằm cùng một split** (`train`, `val`, hoặc `test`).
2. **Deduplication trước khi Split:** Chạy kiểm tra trùng lặp chính xác (SHA-256 trên văn bản đã chuẩn hóa khoảng trắng) và gần trùng lặp (MinHash / Jaccard 5-gram > 0.85) trước khi chia tập.
3. **Cross-Generator Holdout:** Giữ tối thiểu **1–2 họ LLM hoàn toàn không xuất hiện trong `train` và `val`** (ví dụ: Train trên `GPT + Llama`, Evaluate unseen trên `Gemini + DeepSeek`).
4. **Length Matching Control:** Kiểm tra phân bố độ dài (`syllable_len`) giữa lớp Human và AI trong cùng một domain để tránh việc detector học đường tắt theo độ dài văn bản.

---

## 3. Thiết kế Pilot Dataset (Phase 1)

| Thành phần | Quy mô mục tiêu | Vai trò trong thực nghiệm |
|---|---|---|
| **Core Clean Pool (FAIDSet-VI)** | 3,000 docs (1,500 Human / 1,500 AI) | Train (60%) / Val (20%) / In-domain Test (20%) + Cross-Generator Holdout |
| **Cross-Domain Pool (ViDetect Essays)** | 1,000 docs (500 Human / 500 AI) | Cross-Domain Test (Academic → Essay) |
| **Informal/Social Pool (ViAIGS hoặc Pre-2022 + LLM)** | 1,000 docs (500 Human / 500 AI) | Cross-Domain Test (Formal → Informal) |
| **Controlled Counterfactual Suite** | Sinh tự động trên tập Test sạch (× 5 Orthographic + × 4 Stylistic) | Đánh giá RQ1, RQ3, RQ4 có kiểm soát nhân quả |

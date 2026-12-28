# VietRobust-AIGC

**A Controlled Robustness and Calibration Audit of Vietnamese AI-Generated Text Detection under Orthographic, Stylistic, and Cross-Generator Shifts**

## Cấu trúc dự án

```text
VietRobust-AIGC/
├── docs/
│   ├── literature_gap_matrix.md    # Rà soát 18 công trình (2023–2026) & khóa khoảng trống nghiên cứu
│   ├── dataset_audit.md            # Kiểm định FAIDSet, ViDetect, ViAIGS & quy chuẩn chống data leakage
│   └── research_proposal.md        # Đề xuất nghiên cứu & Experimental Protocol chi tiết
├── configs/
│   └── pilot_config.yaml           # Cấu hình thực nghiệm Pilot (RTX 4060 8GB)
├── src/
│   ├── data/
│   │   └── audit_and_split.py      # Deduplication, thống kê dữ liệu, source-group leak-free splitting
│   ├── transforms/
│   │   └── orthographic.py         # 5 phép biến đổi hình thức tiếng Việt (O1–O5) có kiểm soát cường độ & seed
│   └── evaluation/
│       └── metrics.py              # AUROC, AUPRC, TPR@1%FPR, Threshold Drift, ECE, Bootstrap CI, McNemar
└── tests/
    └── test_core.py                # Unit test xác minh pipeline cốt lõi
```

## Cài đặt nhanh

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Chạy kiểm thử cốt lõi

```powershell
python -m unittest discover -s tests -v
```

## Lộ trình thực hiện tiếp theo
1. Tải & audit tập dữ liệu lõi (`ngocminhta/FAIDSet` lọc tiếng Việt và `DanQuang/ViDetect-Dataset`).
2. Chạy `src/data/audit_and_split.py` để tạo `manifest_pilot.jsonl` không rò rỉ dữ liệu.
3. Sinh tập counterfactual kiểm soát bằng `src/transforms/orthographic.py`.
4. Huấn luyện 3 baseline encoders (`PhoBERT-base-v2`, `XLM-R-base`, `mDeBERTa-v3-base`) trên RTX 4060 8GB (3 seeds).
5. Đánh giá Robustness, Tokenizer Fertility, Feature Inversion, và FPR = 1% Threshold Drift.

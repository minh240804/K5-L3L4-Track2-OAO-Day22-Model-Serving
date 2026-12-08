# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Vũ Quang Minh · Máy: [điền chip, RAM, GPU nếu có] · Engine + phiên bản: llama.cpp b13043 (1.1.1-dev)
Model: Qwen3-1.7B (Q4_K_M) · Ngày đo: 2026-12-08

## Khuyến nghị

[điền 2–3 câu: dùng engine nào, bản quant nào, mấy slot (-np); throughput hoặc goodput tại knee dưới SLO; bản đó qua gate hay không.]

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | [điền tên file] | `results/quant.json` |
| Số slot (-np) | [điền] | `results/sweep.json` |
| Knee dưới SLO (req/s) | [điền] | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ [điền] s · ITL ≤ [điền] ms | |

## 1 · KV calculator

- **Công thức đã dùng** (trong `servekit/kv.py`):
  $$\text{bytes/token} = 2 \text{ (K và V)} \times \text{layers} \times \text{kv\_heads} \times \text{head\_dim} \times \text{bytes\_per\_element}$$
  Trong đó `f16 = 2.0 B/element`, `q8_0 = 34/32 = 1.0625 B/element` (32 int8 + 1 fp16 scale). Hàm `attention_shape` từ chối các kiến trúc hybrid (`layer_types` không phải toàn `full_attention`), MLA (`kv_lora_rank`) và sliding-window attention thay vì trả về số sai.
- **Kết quả tính từ `config.json` (tại `f16`, `-c 4096`):**

| Config | Layers | KV heads | Head dim | B/token (`f16`) | KiB/token | MiB @ 4096 |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-0.6B.json` | 28 | 8 | 128 | 114.688 | 112 | 448.0 |
| `Qwen3-1.7B.json` | 28 | 8 | 128 | 114.688 | 112 | 448.0 |
| `Qwen3-4B.json` | 36 | 8 | 128 | 147.456 | 144 | 576.0 |
| `Qwen3-8B.json` | 36 | 8 | 128 | 147.456 | 144 | 576.0 |
| `Qwen3-14B.json` | 40 | 8 | 128 | 163.840 | 160 | 640.0 |

- **Đối chiếu với `llama-server` (`Qwen3-1.7B-Q4_K_M.gguf`, `-c 4096`, `-np 1`):**
  - `f16`: công thức tính **448.00 MiB**, server cấp phát **448.0 MiB** → lệch **+0.00%** (khớp hoàn toàn).
  - `q8_0`: công thức tính **238.00 MiB**, server cấp phát **238.0 MiB** → lệch **+0.00%** (khớp hoàn toàn, giảm ~46.9% bộ nhớ KV so với `f16`).

## 2 · Thứ tự prompt

- **Dự đoán trước khi đo:** Layout A (giữ khối system + 18 tool cố định ở đầu, giờ và câu hỏi ở cuối) sẽ tận dụng tối đa prefix cache (`cache_n` cao, TTFT thấp). Layout B (`reuse 0`) đặt giờ ở đầu làm prefix thay đổi mỗi lượt nên sẽ miss toàn bộ cache (`cache_n` gần 0, TTFT cao). Với `B · reuse 256`, kỳ vọng `--cache-reuse 256` sẽ dịch KV cache để tái sử dụng lại phần block cố định phía sau dòng giờ.
- **Kết quả đo (Qwen3-1.7B-Q4_K_M, 20 lượt, `-np 1`):**

| Biến thể | TTFT trung vị (ms) | `prompt_n` trung vị | `cache_n` trung vị |
|---|---:|---:|---:|
| `A · reuse 0` | 33 | 42 | 2990 |
| `B · reuse 0` | 771 | 3018 | 14 |
| `B · reuse 256` | 660 | 3018 | 14 |

- **Nhận xét & giải thích:** Kết quả **khác dự đoán** ở trường hợp `B · reuse 256`: dù bật `--cache-reuse 256`, `cache_n` trung vị vẫn chỉ đạt `14` và `prompt_n` vẫn là `3018` (giống hệt `B · reuse 0`), khiến TTFT trung vị (660 ms) chậm hơn ~20 lần so với A (33 ms). Lý do là `--cache-reuse` trong `llama.cpp` chỉ bỏ qua các token thừa nằm trong cache (hữu ích khi cắt bớt một đoạn đầu như lịch sử cũ), chứ không bỏ qua được token bị thay đổi ở đầu prompt mới — chỉ một dòng giờ thay đổi ở đầu đã chặn toàn bộ quá trình khớp prefix phía sau. Do đó, muốn tận dụng prefix cache thì bắt buộc phải đặt phần tĩnh (system + tools) lên đầu như layout A.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): [điền ba ngưỡng và một câu lý do]

[điền: bảng kích thước, tg t/s ± độ lệch, pp t/s, mean KLD, same-top %, điểm tiếng Việt, qua/trượt gate. Quant tăng tốc pha nào, không tăng tốc pha nào?]

![Quant ladder](../results/quant.svg)

## 4 · Knee

[điền: p95 TTFT theo rate cho từng -np, knee của từng đường, đổi lại ITL thế nào khi thêm slot.]

![Knee](../results/sweep.svg)

## Giới hạn

[điền: điều gì có thể làm số của bạn sai hoặc không áp dụng được ở nơi khác: máy đang chạy app khác, số lần lặp, model nhỏ hơn đề, tập văn bản KLD nhỏ, task tiếng Việt chỉ 30 câu…]

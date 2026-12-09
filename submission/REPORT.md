# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Vũ Quang Minh · Máy: Windows 10, AMD64 Family 25 Model 68, NVIDIA GeForce RTX 4060 Laptop GPU · Engine + phiên bản: llama.cpp b13043 (1.1.1-dev)
Model: Qwen3-1.7B (`Q4_K_M` và `Q8_0`) · Ngày đo: 2026-12-08 – 2026-12-09

## Khuyến nghị

Sử dụng engine **llama.cpp b13043** với bản **`Qwen3-1.7B-Q8_0.gguf`** và cấu hình **`-np 4`** (`-c 16384`, mỗi slot 4096 token, bố cục prompt A giữ phần tĩnh ở đầu). Bản `Q8_0` **qua gate** (70.0% task tiếng Việt, KLD = 0.0000, same-top = 100%) trong khi `Q4_K_M` trượt cửa 1 (`same-top = 87.99% < 90%`). Tại knee **2.738 req/s** dưới SLO (`TTFT p95 ≤ 2.0 s`, `ITL ≤ 100 ms`), `-np 4` đạt goodput tối đa **2.484 req/s** với `TTFT p95 = 1.04 s` và `ITL p50 = 26 ms` (tốt hơn `-np 1` vốn chỉ đạt goodput `2.132 req/s` và `TTFT p95 = 1.68 s` ở cùng knee).

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | `Qwen3-1.7B-Q8_0.gguf` | `results/quant.json` |
| Số slot (-np) | 4 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 2.738 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2.0 s · ITL ≤ 100 ms | |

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

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): `max_mean_kld ≤ 0.05`, `min_same_top_pct ≥ 90%`, `max_vi_drop_pts ≤ 5` điểm %. Lý do: Trợ lý Vận hành cần giữ độ chính xác tra cứu tiếng Việt và chọn tool ổn định, chỉ chấp nhận sai lệch phân phối nhỏ và không tụt quá 5 điểm % (~1–2/30 câu) so với bản lớn nhất.

| Model | Kích thước | `tg128` (tok/s) | `pp512` (tok/s) | Mean KLD | Same-top % | Điểm VN | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-1.7B-Q4_K_M.gguf` | 1.03 GiB | 145.0 ± 2.0 | 6911 ± 114 | 0.0220 | 88.0% (87.99%) | 21/30 (70.0%) | **TRƯỢT** (cửa 1: `same-top < 90%`) |
| `Qwen3-1.7B-Q8_0.gguf` | 1.71 GiB | 99.2 ± 2.2 | 6546 ± 98 | 0.0000 | 100.0% | 21/30 (70.0%) | **QUA** |

*(Lưu ý: vì không có file base logits 16-bit riêng, KLD ở bảng trên được đo bằng `--base-model models/Qwen3-1.7B-Q8_0.gguf` trên 8 chunk × 512 token; `llama-bench` lặp 3 lần trên `NVIDIA GeForce RTX 4060 Laptop GPU`.)*

- **Quant tăng tốc pha nào?** Quant tăng tốc rõ rệt pha **decode (`tg128`)**: `Q4_K_M` đạt 145.0 tok/s, nhanh hơn **1.46× (+46.2%)** so với `Q8_0` (99.2 tok/s) do decode bị giới hạn bởi băng thông bộ nhớ khi đọc toàn bộ trọng số cho từng token. Ngược lại, pha **prefill (`pp512`)** là compute-bound nên gần như không tăng tốc đáng kể (`6911` vs `6546` tok/s, chỉ chênh ~5.6%).
- **Kết quả gate:** `Q4_K_M` đạt điểm tiếng Việt ngang `Q8_0` (cùng 21/30 = 70.0%) và `mean KLD = 0.0220 ≤ 0.05`, nhưng **trượt** cửa 1 do `same-top = 87.99% < 90%`. Theo quy tắc gate đã đặt trước khi đo, chỉ `Q8_0` qua gate.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Đo open-loop theo nhịp Poisson (20 request/mức, dùng chung seed 22, shared prefix 3k token, `--n-predict 32` với `ignore_eos`, warm-up đủ cho mọi slot) trên `Qwen3-1.7B-Q8_0.gguf` dưới SLO **`TTFT p95 ≤ 2.0 s`** và **`ITL ≤ 100 ms`**:

| `-np` | Knee (req/s) | `p95 TTFT` tại knee (s) | Goodput max (req/s) | `ITL p50` tải nhẹ (ms) | `ITL p50` tại knee (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.738 | 1.68 | 2.132 | 12 | 12 |
| 2 | 1.643 | 1.12 | 1.580 | 14 | 15 |
| 4 | 2.738 | 1.04 | 2.484 | 14 | 26 |

- **Diễn biến theo rate:**
  - `-np 1`: giữ `p95 TTFT` dưới 2 s đến `2.738 req/s` (`1.68 s`), sang `3.286 req/s` vượt SLO (`2.16 s`) và hàng chờ dài ra.
  - `-np 2`: knee tụt xuống `1.643 req/s` (`1.12 s`), từ `2.191 req/s` vọt lên `4.76 s` do tranh chấp giữa 2 slot khi dồn request.
  - `-np 4`: giữ `p95 TTFT` thấp nhất ở mọi mức tải nhẹ/trung bình (`0.39 s` ở `1.095 req/s`, `1.04 s` ở `2.738 req/s`) và đạt goodput cao nhất (**2.484 req/s**), trước khi vỡ SLO ở `3.286 req/s` (`2.67 s`).
- **Đánh đổi khi thêm slot (ITL):** Thêm slot giúp giảm xếp hàng khi request đến dồn (hạ `p95 TTFT` và tăng goodput ở `-np 4`), nhưng đánh đổi bằng nhịp decode chậm hơn: `ITL p50` tăng từ **12 ms** (`-np 1`) lên **26 ms** tại knee (`-np 4`, tối đa 28 ms ở mức cao hơn) do các slot phải chia sẻ băng thông GPU khi decode song song. Tuy nhiên, `26 ms` vẫn thấp hơn rất nhiều so với ngưỡng SLO `100 ms`.

![Knee](../results/sweep.svg)

## Giới hạn

- **Cỡ model nhỏ hơn đề:** Máy dùng `Qwen3-1.7B` (tier 8 GB) thay vì `Qwen3-8B` như đề mặc định, nên tốc độ tuyệt đối (`tg128`, `pp512`) và mức knee (req/s) cao hơn đáng kể so với kịch bản `8B` trên CPU/laptop yếu hơn.
- **Base logits KLD:** Vì chưa có file base logits 16-bit (`BF16`) của GV, bước 3 dùng `Qwen3-1.7B-Q8_0.gguf` làm `--base-model` cho KLD (8 chunk × 512 token). Số KLD của `Q4_K_M` thực chất phản ánh độ lệch so với `Q8_0` chứ không phải `BF16` gốc.
- **Kích thước mẫu & số lần lặp:** `llama-bench` lặp 3 lần (`--repeats 3`); bộ KLD chỉ gồm 8 chunk × 512 token; cửa 3 mới kiểm tra 30 task tiếng Việt ngắn (`n_predict = 32`); bước 4 bắn 20 request/mức và chưa chạy cửa 2 (needle-in-a-haystack ở 16k/32k).
- **Môi trường laptop:** Đo trên laptop có GPU rời (`RTX 4060 Laptop GPU`) chạy Windows 10 trong điều kiện có thể có tiến trình nền và giới hạn nhiệt (thermal throttling) khi chạy liên tục.

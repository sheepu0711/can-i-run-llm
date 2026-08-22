# Can I Run LLM?

Web local kiểm tra một model HuggingFace chạy mượt tới đâu trên máy của bạn (kiểu canirunit.ai).

## Chạy

Dev (Vite, có HMR):

```bash
npm install
npm run dev          # http://localhost:5173
```

Muốn detect phần cứng thật qua `/api/hardware`, chạy song song server Node:

```bash
npm run local        # server.js tại http://localhost:3456 (Vite đã proxy /api)
```

Build production:

```bash
npm run build        # xuất ra dist/
npm run preview
```

## Cách hoạt động

- **Backend** (`server.js`, Node thuần, không dependency): serve frontend + endpoint `/api/hardware`
  tự detect GPU/VRAM (nvidia-smi), RAM, CPU (PowerShell CIM / sysctl trên macOS).
- **Deploy static (Vercel/Netlify...)**: không có backend nên `/api/hardware` không tồn tại —
  app tự fallback sang detect bằng browser API: WebGL/WebGPU (tên GPU → tra bảng specs),
  `navigator.deviceMemory` (RAM, Chrome có thể cap ở 8 GB), `hardwareConcurrency` (threads CPU),
  userAgent (OS). VRAM là ước đoán theo dòng GPU — nên kiểm tra và sửa tay lại.
  `vercel.json` đã cấu hình build bằng Vite (`framework: vite`, output `dist/`).
- **Frontend** (`src/`, Vite + vanilla JS, animation CSS): nhập tên model hoặc link HuggingFace →
  - Lấy metadata từ HF API: số tham số (`safetensors.total`), danh sách file (`tree/main`), `config.json`.
  - Repo GGUF: dùng dung lượng file thật của từng bản quant; tự loại file phụ trợ
    không phải model độc lập (mmproj/vision projector, draft model, adapter/LoRA).
  - Repo safetensors: ước lượng dung lượng theo bits-per-weight từng mức quant (FP16 → Q2_K).
  - Tính KV cache theo context đã chọn (GQA-aware nếu có config), cộng overhead runtime.
  - So với VRAM/RAM → phân bổ GPU/CPU → ước lượng tokens/giây theo băng thông bộ nhớ.
- Thông số phần cứng (kể cả hệ điều hành) có thể sửa tay để giả lập máy khác.
- Kiểm tra tương thích OS/format: MLX & Core ML chỉ chạy trên macOS Apple Silicon;
  AWQ/GPTQ/EXL2/bitsandbytes cần GPU NVIDIA (CUDA) — nếu lệch sẽ báo ngay kèm gợi ý bản thay thế.

## Mô hình ước lượng

- **Bộ nhớ**: tổng = trọng số (params × bits/8 × 1.05) + KV cache/context buffer
  (sàn 0.75–2.5 GB theo context) + ~0.8 GB overhead CUDA/Vulkan.
  Chạy 100% GPU cần VRAM khả dụng ≥ tổng + 0.5 GB; vượt VRAM+RAM → OOM.
- **Tốc độ sinh (decode)**: roofline — `t_token = max(memory-bound, compute-bound)`;
  mỗi token đọc toàn bộ trọng số + KV cache (`(weights + kv) / BW`), compute roof `2·params / FLOPS`.
- **Offload**: chia layer kiểu llama.cpp `-ngl` — đổ đầy VRAM trước, KV đi theo layer;
  `t = (phần GPU + phần CPU) / 0.6` (Amdahl, nghẽn PCIe + RAM).
- **TTFT (prefill)**: compute-bound — `ctx × 2·params / FLOPS_hiệu_dụng` từng phía GPU/CPU.
- Thang đánh giá: ≥25 tok/s rất mượt · 12–25 đủ dùng chat · 5–12 hơi chậm · <3 rất chậm/lag.

## Tham khảo

- [Transformer Inference Arithmetic — Kipply](https://kipp.ly/transformer-inference-arithmetic/) (KV cache, memory-bandwidth bound)
- [Roofline Model — UC Berkeley](https://people.eecs.berkeley.edu/~kubitron/cs252/s14/projects/reports/project17_report.pdf) (memory-bound vs compute-bound)
- [Mastering LLM Techniques: Inference Optimization — NVIDIA](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/) (KV cache, prefill/decode)
- [llama.cpp](https://github.com/ggerganov/llama.cpp) (`--n-gpu-layers`, k-quants/i-quants)
- [LLM-Memory-Calculator](https://huggingface.co/spaces/NyxCode/LLM-Memory-Calculator) · [can-it-run-llm](https://huggingface.co/spaces/Vokturz/can-it-run-llm)

Tốc độ thực tế vẫn phụ thuộc runtime (llama.cpp / Ollama / LM Studio), driver và nhiệt độ máy.

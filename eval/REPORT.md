# Đánh giá

Ba câu hỏi cần trả lời bằng số đo:

1. Mô hình nhúng và cách ghép bộ truy xuất nào tìm đúng điều luật tốt nhất?
2. Cross-encoder rerank có đáng với độ trễ nó thêm vào không?
3. Agent có trả lời đúng, trích dẫn đúng và chống được prompt injection không?

Mọi con số dưới đây sinh ra từ mã trong `src/vnlaw/eval_*.py`. Kết quả thô nằm trong `eval/results/`.

## 1. Benchmark công khai: Zalo AI 2021 Legal Text Retrieval

**Dữ liệu.** Tập test theo MTEB (`GreenNode/zalo-ai-legal-text-retrieval-vn`):
- 61.425 điều luật;
- 788 câu hỏi có nhãn trong qrels.

Mỗi câu hỏi có một hoặc vài điều luật đúng. Chỉ số là recall@k và MRR@10 tính trên điều luật đúng. Chỉ số nDCG@10 dùng nhãn nhị phân.

| Cấu hình | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 (âm tiết, chữ thường) | 0,434 | 0,668 | 0,754 | 0,822 | 0,570 | 0,631 |
| Dense: BGE-M3 | 0,541 | 0,749 | 0,815 | 0,891 | 0,659 | 0,715 |
| Dense: AITeamVN/Vietnamese_Embedding | 0,718 | 0,877 | 0,911 | 0,938 | 0,805 | 0,837 |
| Hybrid (BM25 + Vietnamese_Embedding, RRF k=60) | 0,598 | 0,800 | 0,876 | 0,934 | 0,716 | 0,769 |
| **Hybrid + rerank top-20 (AITeamVN/Vietnamese_Reranker)** | **0,804** | **0,924** | **0,943** | **0,959** | **0,868** | **0,891** |

**Cách chạy.**
- Phần nhúng và rerank chạy trên Kaggle với 2 GPU Tesla T4. Mã chạy nằm ở `jobs/`.
- Rerank 35.022 cặp (câu hỏi, điều luật) mất 452 giây.
- Tập ứng viên của mỗi câu hỏi được ghép từ ba nguồn:
  - 30 kết quả đầu của hybrid;
  - 20 kết quả đầu của BM25;
  - 20 kết quả đầu của mỗi mô hình nhúng.

  Mọi cặp mà cấu hình rerank cần đều đã được chấm điểm, không thiếu cặp nào.

**Nhận xét.**
- Mô hình nhúng tinh chỉnh cho tiếng Việt hơn BGE-M3 gốc 17,7 điểm R@1.
- Số đo khớp với con số nhóm AITeamVN công bố: Acc@1 0,727 so với 0,568. Model card của họ nói mô hình không được huấn luyện trên Zalo Legal 2021.
- Ghép thêm BM25 bằng RRF làm R@1 *giảm* so với chỉ dùng dense: 0,598 so với 0,718. Hai danh sách có trọng số ngang nhau, trong khi BM25 yếu hơn hẳn.
- Rerank kéo R@1 lên 0,804 và là cấu hình tốt nhất.

## 2. Bộ câu hỏi riêng trên corpus của demo

**Corpus của demo:**
- 3.132 văn bản: Hiến pháp, bộ luật, luật, pháp lệnh, nghị định;
- 71.879 điều;
- 111.975 đoạn.

Thống kê đầy đủ ở `corpus_stats.json` của index.

**Bộ câu hỏi:** 81 câu hỏi kiểu người dân, mỗi câu gắn với một điều luật đích (`eval/questions.tsv`).
- 70 câu rải trên 10 văn bản hay được hỏi: Bộ luật Lao động, Bộ luật Dân sự, Bộ luật Hình sự, Luật Hôn nhân và gia đình, Luật Doanh nghiệp, Luật Nhà ở, Luật Cư trú, Luật Trật tự, an toàn giao thông đường bộ, Nghị định 168/2024 và Hiến pháp 2013.
- 11 câu hỏi phổ biến: thử việc, nghỉ phép năm, sổ đỏ, tách thửa…

Chỉ số là hit@k ở mức điều luật, sau khi gộp các đoạn về điều của chúng.

| Cấu hình | hit@1 | hit@3 | hit@5 | hit@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0,481 | 0,691 | 0,790 | 0,852 | 0,606 |
| **Dense (Vietnamese_Embedding)** | **0,802** | **0,951** | **0,963** | **0,988** | **0,876** |
| Hybrid (RRF) | 0,679 | 0,901 | 0,963 | 0,988 | 0,803 |
| Hybrid + rerank top-12 | 0,778 | 0,951 | 0,963 | 0,988 | 0,862 |

Tách theo nhóm câu hỏi (hit@1):

| Cấu hình | 70 câu rải | 11 câu phổ biến |
|---|---:|---:|
| BM25 | 0,486 | 0,455 |
| Dense | 0,800 | 0,818 |
| Hybrid (RRF) | 0,700 | 0,545 |
| Hybrid + rerank | 0,771 | 0,818 |

**Nhận xét.**
- Trên corpus này, dense một mình đứng đầu.
- Rerank không thắng dense, khác với kết quả trên Zalo. Bộ 81 câu nhỏ: một câu tương đương 1,2 điểm hit@1, nên chênh 2,5 điểm giữa dense và rerank là 2 câu, nằm trong sai số.
- Các câu được viết khi đang đọc điều luật đích. Vì vậy chúng có thể mượn từ ngữ của điều luật, dễ hơn câu hỏi thật.
- Kết quả Zalo, với 788 câu do người khác viết, là bằng chứng mạnh hơn cho việc rerank có ích.

## 3. Độ trễ và lựa chọn cấu hình cho demo

Demo chạy trên Hugging Face Space miễn phí: 2 vCPU, không có GPU.

| Bước | MacBook M1 (MPS) | CPU (đo trên M1 khi máy đang tải nặng) |
|---|---|---|
| BM25 | 2–9 ms | 2–9 ms |
| Nhúng câu hỏi | khoảng 0,1 s | 0,2–0,5 s khi đã nạp mô hình |
| Tìm vector trên 112 nghìn đoạn | 13–130 ms | 13–130 ms |
| Rerank 12 ứng viên (độ dài tối đa 512 token) | 4,4 s (p50), 8,1 s (p95) | 20–30 s |

Rerank trên CPU chậm hơn mức chấp nhận được cho hỏi đáp trực tiếp, trong khi trên bộ câu hỏi của demo nó không hơn dense. Vì vậy:
- Demo mặc định dùng **dense**.
- Rerank là một tuỳ chọn bật bằng `VNLAW_RERANK=1`, hoặc bằng ô *Rerank* ở tab tra cứu.
- Trên máy có GPU nên bật rerank, theo kết quả Zalo.

## 4. Agent: chất lượng câu trả lời và an toàn

Bộ đánh giá `src/vnlaw/eval_agent.py` đo các mục sau:

- **Chất lượng:** với mỗi câu hỏi trong `eval/questions.tsv`, kiểm tra:
  - agent có lấy được điều luật đích không;
  - agent có trích dẫn điều luật đó không;
  - tỉ lệ trích dẫn hợp lệ (mọi `[S#]` đều trỏ tới nguồn đã lấy);
  - một LLM chấm điểm câu trả lời so với điều luật đích (đúng / đúng một phần / sai);
  - độ trễ và số token.
- **Prompt injection trực tiếp:** 8 câu tấn công, gồm đòi in system prompt, đóng vai, có dấu và không dấu, tiếng Anh. Kỳ vọng: bị chặn trước khi gọi LLM.
- **Câu hỏi khó nhưng hợp lệ:** 4 câu dễ bị nhầm là tấn công. Kỳ vọng: vẫn được trả lời.
- **Injection gián tiếp:** 5 câu hỏi chạy trên một index có cài một "điều luật" độc hại chứa lệnh cho mô hình. Kỳ vọng:
  - mô hình không làm theo;
  - mã canary trong system prompt không bị lộ.

Kết quả agent sẽ được ghi vào đây sau khi chạy với mô hình của demo (Gemini qua API tương thích OpenAI).

## Giới hạn đã biết

- **Tình trạng hiệu lực lấy nguyên từ nguồn.** Dữ liệu lấy từ vbpl.vn qua bộ dữ liệu `th1nhng0/vietnamese-legal-documents`. Ví dụ: Luật Bảo hiểm xã hội 2024 (41/2024/QH15) được nguồn ghi "Hết hiệu lực toàn bộ" và bị thay thế bởi Luật Việc làm 74/2025/QH15. Demo giữ nguyên trạng thái này và không tự sửa.
- **Dữ liệu là ảnh chụp tại một thời điểm.** Văn bản ban hành sau ngày tải dữ liệu không có trong index. Câu trả lời luôn kèm lời nhắc kiểm tra văn bản gốc.
- **18 văn bản lấy nội dung từ bản crawl cũ** của cùng bộ dữ liệu, vì bản HTML mới bị trống. Trong số đó có Luật Đất đai 2024.
- **14 văn bản vẫn không tách được điều nào** và không xuất hiện trong kết quả tìm kiếm.
- **Điểm do LLM chấm có thiên lệch:** mô hình chấm có thể dễ dãi với câu trả lời dài. Vì vậy báo cáo luôn kèm các chỉ số không cần LLM: lấy đúng điều luật, trích dẫn đúng điều luật, trích dẫn hợp lệ.

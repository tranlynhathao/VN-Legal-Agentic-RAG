### Cách hệ thống hoạt động

1. **Agent** nhận câu hỏi, tự quyết định gọi công cụ nào: `search_law` (tìm Điều liên quan), `get_article` (lấy toàn văn một Điều), `document_status` (xem hiệu lực và các văn bản sửa đổi, thay thế).
2. **Tra cứu**: mặc định là tìm kiếm vector (`AITeamVN/Vietnamese_Embedding`) trên 111.975 đoạn, gom về cấp Điều. Chế độ tùy chọn kết hợp thêm BM25 trên âm tiết tiếng Việt bằng Reciprocal Rank Fusion rồi xếp hạng lại bằng cross-encoder (`AITeamVN/Vietnamese_Reranker`): tốt nhất trên benchmark Zalo nhưng chậm trên CPU.
3. **Trả lời có trích dẫn**: mỗi Điều lấy được mang một mã nguồn `[S1]`, `[S2]`…; câu trả lời phải dẫn mã nguồn, và hệ thống kiểm tra mọi mã được dẫn đều là Điều đã thực sự lấy được.
4. **Chống prompt injection**: lọc câu hỏi có dấu hiệu thay đổi chỉ dẫn; văn bản tra cứu được đánh dấu là dữ liệu và được quét; một mã bí mật trong system prompt phát hiện nếu prompt bị lộ. Công cụ chỉ đọc, không truy cập URL.

### Dùng như một MCP server

Bản demo này cũng là một MCP server (streamable HTTP) với ba công cụ `search_law`, `get_article`, `document_status`.
Thêm vào cấu hình MCP của Claude Desktop, Cursor hoặc agent khác:

```json
{
  "mcpServers": {
    "vn-legal": { "url": "https://tranlynhathao--vn-legal-assistant-web.us-east.modal.run/mcp/" }
  }
}
```

Hoặc chạy cục bộ qua stdio: `VNLAW_INDEX=./index uv run vnlaw-mcp`.

### Dữ liệu

Văn bản từ vbpl.vn (Cơ sở dữ liệu quốc gia về văn bản pháp luật, Bộ Tư pháp) qua bộ dữ liệu mở
[`th1nhng0/vietnamese-legal-documents`](https://huggingface.co/datasets/th1nhng0/vietnamese-legal-documents) (CC BY 4.0).
Chỉ gồm Hiến pháp, Bộ luật, Luật, Pháp lệnh và Nghị định có trạng thái còn hiệu lực, hết hiệu lực một phần hoặc chưa có hiệu lực theo dữ liệu nguồn.
Trạng thái hiệu lực lấy nguyên từ nguồn và có thể chậm cập nhật; luôn đối chiếu văn bản chính thức trước khi sử dụng.

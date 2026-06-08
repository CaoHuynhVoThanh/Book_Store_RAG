# Vietnamese Book RAG System

## Mục đích

Dự án này xây dựng một hệ thống RAG (Retrieval-Augmented Generation) cho sách tiếng Việt, hướng tới:

- Tìm kiếm sách dựa trên truy vấn người dùng bằng cách kết hợp tìm kiếm siêu dữ liệu và truy vấn embedding
- Ưu tiên truy vấn theo tác giả và tiêu đề khi có thể
- Thực hiện truy xuất bằng Qdrant vector database
- Rerank các kết quả sơ bộ bằng CrossEncoder để chọn ra những cuốn sách phù hợp nhất
- Kết hợp với LLM để sinh đề xuất sách theo ngữ cảnh

## Các công nghệ sử dụng

- Python
- Qdrant (`qdrant-client`) cho vector database
- `sentence-transformers` cho embedding và CrossEncoder reranking
- `underthesea` cho xử lý tiếng Việt (tokenization, NER)
- `rapidfuzz` cho fuzzy matching tác giả / tiêu đề
- `google-generativeai` hoặc Gemini API client cho phần LLM
- `PyYAML` cho cấu hình
- `python-dotenv` để nạp biến môi trường

## Thành phần chính

### Cấu trúc chính

- `config/config.yaml` - cấu hình embedding model, Qdrant, retriever và LLM
- `requirements.txt` - danh sách thư viện Python cần cài

### Thư mục `src`

- `src/rag/embedder.py`
  - Khởi tạo model embedding
  - Tạo vector embedding cho văn bản
  - Chuyển dữ liệu thành điểm Qdrant

- `src/rag/vector_store.py`
  - Kết nối Qdrant
  - Tạo collection nếu cần
  - Thực hiện tìm kiếm vector
  - Lọc truy vấn theo `author` hoặc `title`

- `src/rag/retriever.py`
  - Điều phối luồng truy xuất
  - Phân tích truy vấn bằng `keyword_extract`
  - Tìm tác giả/tiêu đề phù hợp trước
  - Fallback sang truy vấn cosine similarity
  - Rerank với `sentence_transformers.CrossEncoder`

- `src/processing/keyword_extract.py`
  - Xử lý truy vấn tiếng Việt
  - Tách tên người, địa danh, từ phủ định

- `src/core/gemini_client.py`
  - Khởi tạo client với Gemini API
  - Gọi LLM để sinh văn bản hoặc trích xuất query

- `src/prompts/templates.py`
  - Prompt cho truy vấn extraction và recommendation

### Script chạy thử

- `scripts/test_retrieval.py`
  - Kiểm tra pipeline truy vấn cơ bản và in kết quả

- `scripts/test_retrieval_with_lmm.py`
  - Dùng LLM để chuẩn hóa truy vấn và sinh đề xuất sách

- `scripts/build_embeddings.py` (nếu hiện có)
  - Tạo các vector embedding ban đầu và upsert vào Qdrant

## Cách dùng

1. Cài dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Chạy Qdrant:
   ```bash
   docker run -d -p 6333:6333 -v "${PWD}/data/qdrant_storage:/qdrant/storage" qdrant/qdrant
   ```

3. Cấu hình `config/config.yaml`:
   - `embedding_model.name`
   - `vector_store.host` và `port`
   - `vector_store.collection_name`
   - `retriever.reranker_model`
   - `llm.model`

4. Thiết lập biến môi trường LLM:
   - `GEMINI_API_KEY`

5. Chạy thử retrieval:
   ```bash
   python scripts/test_retrieval.py
   ```

6. Chạy thử pipeline LLM + retrieval:
   ```bash
   python scripts/test_retrieval_with_lmm.py
   ```

## Hạn chế hiện tại

- Chưa có giao diện người dùng, chỉ chạy bằng script
- Phụ thuộc nhiều vào dữ liệu payload Qdrant: cần có `title`, `author`, `summary`
- `CrossEncoder` có thể chạy chậm trong môi trường sản xuất, đặc biệt khi rerank nhiều candidate
- Prompt hiện tại chỉ nhận `title` và `summary` làm context nếu không điều chỉnh, nên LLM có thể bỏ qua `author`
- Nếu Qdrant collection chưa được load đầy đủ hoặc cấu hình sai, pipeline sẽ không trả kết quả hợp lệ
- Xử lý đầu ra LLM bằng regex/`yaml.safe_load()` chưa đủ chắc chắn khi LLM sinh định dạng khác
- `underthesea` chỉ phù hợp với tiếng Việt; các truy vấn khác có thể bị phân tích sai

## Gợi ý cải tiến

- Bổ sung script kiểm tra và load dữ liệu sách vào Qdrant
- Mở rộng `context` gửi tới LLM để bao gồm `author` rõ ràng
- Thêm logging, retry và kiểm tra lỗi cho Qdrant + LLM
- Triển khai API nhỏ hoặc UI web để tương tác dễ dàng
- Sử dụng model reranker cached/local để tránh tải lại model mỗi lần

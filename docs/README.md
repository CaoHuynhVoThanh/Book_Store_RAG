1. Để chạy Qdrant với các Collections đã thêm vào, chạy lệnh (cần có docker):
docker run -d -p 6333:6333 `
-v ${PWD}/data/qdrant_storage:/qdrant/storage `
qdrant/qdrant


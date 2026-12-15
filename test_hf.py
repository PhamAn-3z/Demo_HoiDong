from transformers import AutoModel, AutoTokenizer
from datasets import load_dataset

# 1. Tên ngắn kiểu cũ -> kiểm tra nối bí danh về google-bert/bert-base-uncased
tok = AutoTokenizer.from_pretrained("bert-base-uncased")

# 2. Tên đầy đủ + nạp mô hình thật (vì .venv bạn đã có torch GPU)
model = AutoModel.from_pretrained("google-bert/bert-base-uncased")

# 3. Dataset dạng thư mục plain_text
ds = load_dataset("stanfordnlp/imdb", split="test[:10]")

# 4. Kho CHƯA đăng ký ở Sources -> kiểm tra xem tab Sources có bị rác không
gpt2_tok = AutoTokenizer.from_pretrained("gpt2")

print("Xong!", tok.vocab_size, model.config.model_type, len(ds), gpt2_tok.vocab_size)
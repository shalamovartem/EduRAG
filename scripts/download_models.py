from huggingface_hub import snapshot_download
from backend.config import MODEL_ID, EMBED_ID
for model in (EMBED_ID, MODEL_ID):
    print('Downloading:',model)
    snapshot_download(repo_id=model,ignore_patterns=['*.onnx','onnx/*','openvino/*','*.h5','*.msgpack','*.bin','*.ot'])

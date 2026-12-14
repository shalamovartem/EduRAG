import time
import httpx
for _ in range(60):
    try:
        if httpx.get('http://127.0.0.1:8000/api/v1/health',timeout=1).is_success:
            raise SystemExit(0)
    except httpx.HTTPError:
        pass
    time.sleep(1)
raise SystemExit(1)

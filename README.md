# Demo 3 Streamlit App — Kiểm Chứng Thiên Kiến & Bản Đồ Nhiệt Tương Tác

Ứng dụng chuyển thể từ `demo3_streamlit.py` và Demo 3A/3B trong `meaningful_perturbation_demos.ipynb` (Fong & Vedaldi, ICCV 2017 — *Interpretable Explanations of Black Boxes by Meaningful Perturbation*), sử dụng mô hình **GoogLeNet (ImageNet-1K)** và hỗ trợ kéo/thay đổi kích thước khung đỏ trực tiếp bằng chuột (`streamlit-cropper`).

## Triển khai 1-click lên Streamlit Community Cloud (Link cố định 24/7)

Bấm vào đường link dưới đây để deploy thẳng từ GitHub repository này lên Streamlit Community Cloud (miễn phí, mở trên mọi máy mà không cần bật máy cá nhân):

👉 **https://share.streamlit.io/deploy?repository=abccatu-arch/meaningful-perturbation-demo3&branch=main&mainModule=demo3_streamlit.py**

## Chạy trên máy khác bằng `git clone`

```bash
git clone https://github.com/abccatu-arch/meaningful-perturbation-demo3.git
cd meaningful-perturbation-demo3
pip install -r requirements.txt
streamlit run demo3_streamlit.py
```

## Cấu trúc thư mục

- `demo3_streamlit.py`: Mã nguồn ứng dụng Streamlit (đã sửa tọa độ `Khung A` / `Khung B` cho ảnh `tench`, thêm ảnh `trombone`, tự fallback CPU an toàn khi GPU chưa khớp bản PyTorch, lưu cache bản đồ nhiệt vào `cache/`).
- `demo_images/`: 8 ảnh mẫu bài báo (`tench.jpg`, `flute.png`, `sign.jpg`, `samoyed.jpg`, `espresso.jpg`, `pickup.png`, `chocolate_sauce.jpg`, `trombone.png`).
- `cache/`: Chứa sẵn cache bản đồ nhiệt `tench` (250 vòng lặp) giúp lần mở đầu tiên tức thì.
- `.streamlit/config.toml`: Cấu hình gọn nhẹ tương thích cả local lẫn Streamlit Community Cloud.
- `run_demo3_local.bat`: Mở app 1-click trên Windows (`http://localhost:8501` và mạng LAN).
- `run_demo3_public.bat`: Mở app 1-click kèm Cloudflare Quick Tunnel (`https://*.trycloudflare.com`, cần `bin/cloudflared.exe`).

> **Mẹo CPU/GPU:** Mặc định app tự kiểm tra kiến trúc GPU. Nếu muốn ép chạy thử thiết bị cụ thể, đặt biến môi trường `DEMO3_DEVICE=cpu` hoặc `DEMO3_DEVICE=cuda`.

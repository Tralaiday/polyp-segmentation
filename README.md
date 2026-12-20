# Polyp Segmentation

Đề tài môn Thị giác máy tính: Xây dựng hệ thống phân đoạn polyp trong ảnh nội soi đại trực tràng bằng PraNet kết hợp tiền xử lý và hậu xử lý ảnh.

Đề tài sử dụng U-Net làm mô hình cơ sở và PraNet làm mô hình chính. Ngoài việc so sánh chất lượng phân đoạn của hai mô hình, đề tài khảo sát ảnh hưởng của CLAHE và các phép toán hình thái học đến kết quả dự đoán của PraNet.

## Dữ liệu và mô hình

Bộ dữ liệu [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) gồm 1.000 ảnh nội soi chứa polyp và mask tương ứng, được chia cố định thành 800 ảnh train, 100 ảnh validation và 100 ảnh test. Ảnh đầu vào được đưa về kích thước 352 × 352.

- **U-Net:** kiến trúc encoder–decoder kết hợp skip connection, sử dụng BCE Loss.
- **PraNet:** sử dụng backbone Res2Net-50 với trọng số tiền huấn luyện, Parallel Partial Decoder (PPD) và Reverse Attention (RA), sử dụng Structure Loss.

Hai mô hình được huấn luyện với Adam, learning rate `1e-4` trong 30 epoch. Checkpoint được chọn theo Dice trên tập validation. Ngưỡng phân đoạn là 0.5.

## Kết quả thực nghiệm

Kết quả trên 100 ảnh thuộc tập test:

| Phương án | Dice | IoU | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| U-Net | 0.8022 | 0.7028 | 0.8191 | 0.8514 |
| PraNet | 0.8856 | 0.8233 | 0.9000 | 0.9068 |
| PraNet + Opening | 0.8856 | 0.8233 | 0.9001 | 0.9067 |

PraNet cho kết quả phân đoạn tốt hơn U-Net trong thiết lập thực nghiệm này. Trên tập validation, CLAHE làm giảm chất lượng phân đoạn, còn Opening và Closing với kernel 3 × 3 chỉ tạo ra thay đổi nhỏ. Opening được chọn trên validation nhưng kết quả test cho thấy mức cải thiện không đáng kể.

## Cấu trúc thư mục

```text
polyp-segmentation/
├── notebooks/         # Chuẩn bị dữ liệu, huấn luyện, đánh giá và demo
├── src/
│   ├── data/          # Dataset, DataLoader và transforms
│   ├── models/        # U-Net, PraNet và các module thành phần
│   ├── training/      # Loss, metrics và trainer
│   ├── inference/     # Dự đoán và hậu xử lý mask
│   └── utils/         # Cấu hình và trực quan hóa
├── splits/            # Danh sách ảnh train, validation và test
├── demo/              # Ứng dụng Gradio
├── requirements.txt
└── README.md
```

## Hướng dẫn chạy

Các notebook được thiết kế chủ yếu cho Google Colab; notebook huấn luyện PraNet cũng hỗ trợ Kaggle. Nên sử dụng GPU khi huấn luyện. Môi trường cần có PyTorch và các thư viện trong `requirements.txt`.

Tải bộ dữ liệu Kvasir-SEG và đặt file `Kvasir-SEG.zip` trong thư mục `MyDrive/PolypSegmentationStorage/datasets/` trên Google Drive. Chạy các notebook theo thứ tự:

| Notebook | Nội dung |
| --- | --- |
| [00_setup](notebooks/00_setup.ipynb) | Thiết lập môi trường |
| [01_dataset](notebooks/01_dataset.ipynb) | Chuẩn bị và kiểm tra dữ liệu |
| [02_unet_baseline](notebooks/02_unet_baseline.ipynb) | Huấn luyện U-Net |
| [03_pranet](notebooks/03_pranet.ipynb) | Huấn luyện PraNet |
| [04_evaluation_ablation](notebooks/04_evaluation_ablation.ipynb) | So sánh mô hình, khảo sát tiền/hậu xử lý và đánh giá |
| [05_demo](notebooks/05_demo.ipynb) | Chạy ứng dụng phân đoạn |
| [06_analysis_visualization](notebooks/06_analysis_visualization.ipynb) | Phân tích dữ liệu và trực quan hóa kết quả đã lưu |
| [07_stratified_evaluation](notebooks/07_stratified_evaluation.ipynb) | Đánh giá bổ sung CLAHE, Opening và Closing theo kích thước/hình dạng polyp |

Checkpoint và kết quả thực nghiệm được lưu ngoài repository. Trên Colab, chúng được lưu trong thư mục `PolypSegmentationStorage` trên Google Drive. Tập test chỉ được đánh giá sau khi đã chốt cấu hình dựa trên validation.

Notebook 07 thực hiện phân tích bổ sung sau thuyết trình trên 100 ảnh test cố định: dùng checkpoint và cấu hình đã chốt, phân nhóm theo ngưỡng tính từ tập train, không huấn luyện hoặc lựa chọn lại mô hình. Chạy trên runtime Colab mới, sau notebook 04; kết quả được lưu riêng tại `PolypSegmentationStorage/outputs/stratified_evaluation/run_<timestamp>/`.

## Demo

Chạy `05_demo.ipynb` với checkpoint PraNet và file `selected_config.json` từ bước đánh giá. Ứng dụng Gradio cho phép tải ảnh nội soi lên và hiển thị mask nhị phân, ảnh overlay cùng thời gian xử lý. Demo phục vụ mục đích minh họa, không dùng để chẩn đoán y khoa.

## Tài liệu tham khảo

1. Ronneberger et al. (2015). [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597).
2. Fan et al. (2020). [PraNet: Parallel Reverse Attention Network for Polyp Segmentation](https://arxiv.org/abs/2006.11392) — [mã nguồn gốc](https://github.com/DengPingFan/PraNet).
3. Jha et al. (2020). [Kvasir-SEG: A Segmented Polyp Dataset](https://datasets.simula.no/kvasir-seg/).

# Nguyễn Lê Trọng Mạnh · Nhận diện đồ bảo hộ ở công trường

MSSV 2A202603857 · Lab N20

## 1. Bài toán và dữ liệu

Một người giám sát an toàn có thể dùng bộ phát hiện để chọn những khung hình cần xem lại. Bỏ sót một người thiếu mũ đáng lo hơn một cảnh báo thừa, nhưng quá nhiều cảnh báo cũng làm mất thời gian kiểm tra. Vì vậy bài dùng mAP50–95 làm chỉ số chính và theo dõi thêm recall. Recall trong bảng thí nghiệm là trung bình các lớp, nên riêng nó chưa trả lời được câu hỏi “bỏ sót bao nhiêu người thiếu mũ?”.

Construction-PPE có 1.000 ảnh, gồm cả ảnh chụp và ảnh tạo sinh. Bộ nhãn có 12 lớp, trong đó có người, xe nâng, găng tay và các vùng nhìn thấy người thiếu đồ bảo hộ. Bộ gốc chia 800 ảnh train và 200 ảnh val. [Nguồn dữ liệu của Ultralytics](https://docs.ultralytics.com/datasets/detect/construction-ppe/) · [Giấy phép CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Notebook gộp hai tập gốc và chia lại theo tên ảnh với seed 0. Chạy lại bước chuẩn bị trên máy cho đúng 600 ảnh train, 200 val và 200 test. Cả 1.000 tệp ảnh sau khi chia có mã SHA-256 khác nhau. Cấu hình không có mã công trường, video hay buổi chụp để tách theo nguồn, nên các cảnh gần giống nhau vẫn có thể xuất hiện ở hai tập.

## 2. Baseline

Run `base_s0` dùng YOLO26n với trọng số khởi tạo `yolo26n.pt`, ảnh đầu vào 640, batch 16 và 30 epoch. Optimizer là AdamW, với `lr0=0.002`. Trên đường LR của nhóm tham số `pg0`, mức cao nhất vào khoảng 0,00185 ở epoch 3. LR sau đó giảm tuyến tính về 0,000086 ở epoch 30. Đỉnh không đạt 0,002 vì lịch linear đã bắt đầu giảm ngay trong lúc warmup.

Run chạy trên Colab với Tesla T4, torch 2.14.1+cu130 và Ultralytics 8.4.226, mất khoảng 17 giây mỗi epoch, tổng cộng **8,4 phút** kể cả bước val sau mỗi epoch. Checkpoint `best.pt` được đo lại trên val bằng `tools/evaluate.py` với ngưỡng mặc định:

| Run | mAP50–95 | mAP50 | Precision | Recall |
|---|---:|---:|---:|---:|
| base_s0 | **0,517** | 0,739 | 0,854 | **0,676** |

Nguồn: `runs/base_s0/eval_val.json` và `runs/base_s0/results.csv`. Precision cao hơn recall khoảng 0,18, nghĩa là mô hình bỏ sót nhiều hơn báo nhầm. Đây đúng là loại lỗi đắt hơn với người giám sát ở mục 1.

## 3. Chẩn đoán

Trong 10 epoch đầu, mAP50–95 tăng từ khoảng 0,06 lên 0,46. Hai mươi epoch tiếp theo chỉ thêm khoảng 0,05. Box loss trên train giảm từ khoảng 1,70 xuống 1,17 và trên val từ khoảng 1,85 xuống 1,11. Cuối lượt chạy, hai đường loss vẫn đi xuống, còn mAP gần như đi ngang. Đường cong này chưa cho thấy dấu hiệu overfit rõ.

![Box loss trên train và val, mAP50–95 trên val và LR từng epoch của baseline seed 0](figures/colab_base_s0_curves.png)

Ở ảnh 248, người đứng bên phải có đội mũ. Bên trái, đầu chồng ống lại nhận một khung `no_helmet`. Ở ảnh 127, người mặc áo xám được gán nhãn `no_vest`, nhưng mô hình dự đoán `vest` với confidence 0,6. Ảnh 390 có hai bàn tay trần được gán nhãn và một chiếc giày ở mép dưới bên trái. Mô hình báo `no_boots` với confidence 0,7 ở chiếc giày đó, dù bộ nhãn gốc không đánh dấu vùng này. Trường hợp cuối cần người rà lại nhãn trước khi kết luận mô hình báo nhầm.

![Ba ảnh val, nhãn gốc ở bên trái và khung dự đoán của baseline ở bên phải](figures/colab_base_s0_errors.jpg)

Ảnh của Ultralytics, đã thu nhỏ, vẽ một số nhãn để đối chiếu và ghép với phần dự đoán cắt từ notebook. [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Từ đường cong và các ảnh lỗi, tôi đặt ba giả thuyết. Mỗi giả thuyết được kiểm bằng một run chỉ đổi một yếu tố so với baseline, cùng seed 0:

1. **Lịch LR giảm quá sớm (WSD, `--schedule wsd --decay 0.2`).** mAP đi ngang ở cuối đúng lúc LR chỉ còn dưới 10% giá trị đỉnh, trong khi cả hai đường loss vẫn giảm. WSD giữ LR ở mức đỉnh trong 80% số epoch rồi mới giảm. Nếu baseline dừng học vì LR về gần 0, WSD sẽ cho mAP50–95 trên val cao hơn 0,517. Nếu không cao hơn, giới hạn nằm ở cỡ mô hình hoặc dữ liệu chứ không ở lịch LR.
2. **Mô hình nhạy với ánh sáng công trường (`hsv_v=0.6`).** Ảnh có cả vùng nắng gắt lẫn vùng bóng râm. Nếu một phần số vật bị bỏ sót là do độ sáng, tăng biên độ biến thiên độ sáng khi tăng cường dữ liệu sẽ làm recall cao hơn 0,676 mà precision không giảm nhiều. Nếu recall không tăng, các ca bỏ sót có nguyên nhân khác, ví dụ vật nhỏ hoặc nhãn nhập nhằng như ảnh 390 ở trên.
3. **Fine-tune toàn bộ ngay từ đầu làm hỏng đặc trưng pretrained (LP-FT, `--lpft 10 --freeze-layers 10`).** Tập train chỉ có 600 ảnh, nên giữ nguyên bộ trích đặc trưng trong giai đoạn đầu có thể có lợi. Tuy vậy, val loss của baseline không tăng ở bất kỳ đoạn nào, nên tôi dự đoán LP-FT **khó giúp**. Nếu LP-FT thua baseline, kết quả đó khớp với chẩn đoán "không overfit".

## 4. Thí nghiệm

Cả ba cấu hình dùng cùng dữ liệu, số epoch, batch và trọng số khởi tạo với baseline. `wsd` thay lịch LR, với 20% số epoch dành cho giai đoạn giảm LR. `hsv` đổi mức biến thiên độ sáng thành `hsv_v=0.6`. `lpft` đóng băng 10 lớp đầu trong 10 epoch rồi mở lại để tinh chỉnh 20 epoch với LR đầu giai đoạn bằng một phần mười LR ban đầu. Mọi run đều dùng seed 0 và được đo trên val bằng checkpoint `best.pt` với ngưỡng mặc định. Nguồn: `runs/<run>/eval_val.json`. Cột thời gian lấy từ cột `time` cuối cùng trong `results.csv`. Riêng LP-FT là tổng thời gian của hai giai đoạn.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | mAP50–95 (val) | Recall (val) | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | — | — | 0,517 | 0,676 | 8,4 | Mốc so sánh. Precision 0,854. |
| wsd_s0 | Lịch LR WSD, `--decay 0.2` | LR giảm quá sớm | **0,520** | **0,680** | 8,5 | Hơn baseline +0,003 mAP và +0,003 recall, chỉ trên một seed. Mức hơn rất nhỏ, cần seed 1 (mục 5). Được chọn để so ghép cặp vì cao nhất cả hai metric. |
| hsv_s0 | `hsv_v=0.6` | Nhạy với ánh sáng | 0,513 | 0,669 | 8,4 | Kém baseline −0,004 mAP và −0,008 recall, precision giảm từ 0,854 xuống 0,832. Không thấy dấu hiệu ủng hộ giả thuyết. |
| lpft_s0 | Đóng băng 10 layer trong 10 epoch, rồi fine-tune 20 epoch với LR ×0,1 | Fine-tune toàn bộ làm hỏng đặc trưng | 0,488 | 0,621 | 2,7 + 5,7 | Thua rõ nhất: −0,028 mAP, −0,055 recall. Precision lại tăng lên 0,903, tức là mô hình báo ít hơn và bỏ sót nhiều hơn. Đúng như dự đoán ở mục 3. |
| base_s1 | — (seed 1) | — | 0,515 | 0,675 | 8,6 | Baseline ở seed thứ hai, dùng để so ghép cặp ở mục 5. |
| wsd_s1 | Lịch LR WSD, `--decay 0.2` (seed 1) | LR giảm quá sớm | 0,518 | 0,687 | 8,5 | Lại hơn base_s1 +0,003 mAP và +0,013 recall. Cùng chiều với seed 0. |

**Vì sao từng kỹ thuật có hoặc không có tác dụng:**

- **WSD.** LR giữ ở mức 0,002 từ epoch 4 đến epoch 24. Cùng thời điểm epoch 24, LR của baseline chỉ còn khoảng 0,0005. Sau epoch 24 WSD mới bắt đầu giảm LR, và mAP đạt cao nhất đúng ở epoch cuối (0,518 trong `results.csv`). Điều này khớp với giả thuyết rằng baseline dừng học vì LR về gần 0. Tuy vậy mức tăng chỉ 0,003, nhỏ hơn mức chênh giữa hai seed của baseline trong ví dụ ở README (khoảng 0,01, cùng dữ liệu nhưng 12 epoch). Vì vậy một seed chưa đủ để kết luận.
- **HSV.** Recall không tăng mà còn giảm nhẹ. Các ca bỏ sót ở mục 3 (đầu chồng ống bị nhận nhầm là `no_helmet`, nhãn `no_vest` và `no_boots` nhập nhằng) không có dạng "vật nằm trong vùng tối hoặc chói". Biến thiên độ sáng mạnh hơn có thể chỉ khiến dữ liệu train khó hơn mà không sửa được đúng loại lỗi đang gặp.
- **LP-FT.** Giai đoạn 1 chỉ đạt mAP 0,461 sau 10 epoch, trong khi baseline đã đạt 0,458 ở epoch 10. Như vậy việc đóng băng không giúp học nhanh hơn. Sang giai đoạn 2, LR chỉ còn 0,0002 rồi giảm tiếp, quá nhỏ để các layer vừa mở kịp thích nghi trong 20 epoch. Val loss của baseline không tăng, nên ngay từ đầu không có đặc trưng pretrained nào bị hỏng để LP-FT bảo vệ. Hai yếu tố cùng thay đổi ở đây (đóng băng và LR giai đoạn 2 thấp hơn 10 lần) là cấu hình mặc định của `--lpft`. Đây là một hạn chế của phép thử này.

Tổng chi phí cho bốn run seed 0 là khoảng 34 phút GPU T4.

![mAP50–95 trên val của bốn run seed 0](runs/val_bars.png)

**Tìm LR cho WSD (sàng lọc trên val).** WSD thắng nhờ giữ LR cao lâu hơn, nên tôi kiểm tra xem `lr0=0.002` có phải là giá trị tốt nhất không. Tôi sàng lọc thêm ba giá trị `lr0` với cấu hình WSD, seed 0, đủ 30 epoch. Mỗi run chỉ đổi `lr0` so với `wsd_s0`. Kế hoạch ngân sách: chọn cấu hình tốt nhất ở seed 0, và chỉ chạy xác nhận ở seed 1 nếu cấu hình đó không phải `wsd`.

| Run | Thay đổi so với wsd | Giả thuyết kiểm | mAP50–95 (val) | Recall (val) | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| wsdlr1_s0 | `lr0=0.001` | LR 0,002 quá cao | 0,511 | 0,665 | 8,5 | Kém wsd_s0 (`lr0=0.002`, mAP 0,520, recall 0,680, xem bảng trên) −0,009 mAP. LR thấp hơn khiến mô hình học chậm hơn trong 30 epoch. |
| wsdlr3_s0 | `lr0=0.003` | LR 0,002 quá thấp | 0,513 | 0,672 | 8,5 | Kém −0,007 mAP. |
| wsdlr5_s0 | `lr0=0.005` | LR 0,002 quá thấp | 0,505 | 0,680 | 8,5 | Kém −0,015 mAP, precision giảm từ 0,865 xuống 0,818. LR quá cao làm mô hình báo nhiều khung sai hơn. |

Kết quả có dạng chữ U ngược với đỉnh ở `lr0=0.002`, nên giả thuyết "0,002 chưa tối ưu" không được ủng hộ. Vì giá trị tốt nhất vẫn là cấu hình cũ, tôi không chạy seed 1 cho các giá trị khác, và cấu hình chốt giữ nguyên là `wsd`. Lưới chỉ có 3 điểm và mỗi điểm 1 seed, nên các chênh lệch dưới khoảng 0,005 vẫn có thể là nhiễu. Kết luận chắc nhất là: tăng hoặc giảm LR từ 2 đến 2,5 lần không giúp, và 0,005 thì rõ ràng là quá cao. Chi phí sàng lọc khoảng 26 phút T4. Run `wsdlr5_s0` bị Colab ngắt một lần. Thư mục dở dang được cất sang `_broken_*`, và run được train lại từ đầu với cùng cấu hình.

## 5. So sánh công bằng

WSD được chọn từ bảng seed 0 ở mục 4. Sau đó tôi chạy thêm seed 1 cho cả `base` và `wsd` với cấu hình giữ nguyên, rồi so sánh ghép cặp theo seed bằng `tools/compare.py`. Nguồn: `runs/compare_base_vs_wsd_val_map50_95.json` và `runs/compare_base_vs_wsd_val_recall.json`.

| Seed | base mAP50–95 | wsd mAP50–95 | Hiệu | base recall | wsd recall | Hiệu |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0,5167 | 0,5200 | +0,0033 | 0,6765 | 0,6798 | +0,0034 |
| 1 | 0,5146 | 0,5176 | +0,0030 | 0,6746 | 0,6871 | +0,0126 |
| **Trung bình [min, max]** | | | **+0,0031 [+0,0030; +0,0033]** | | | **+0,0080 [+0,0034; +0,0126]** |

Output của `compare.py` (rút gọn, số lấy từ JSON):

```text
$ python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric map50_95
metric: map50_95 (val)   pairs: 2 seeds [0, 1]
  seed 0:  A 0.5167  B 0.5200  B-A +0.0033
  seed 1:  A 0.5146  B 0.5176  B-A +0.0030
sign-flip p = 0.500 (smallest possible with n=2: 0.500)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)
```

**Đọc kết quả.** Ở cả hai cặp seed, WSD đều hơn baseline, cả về mAP50–95 lẫn recall. Khoảng min–max của hai metric không cắt 0. Recall không bị đổi lấy mAP: cả hai cùng tăng, precision gần như giữ nguyên (seed 1: 0,850 so với 0,850). Tuy vậy, với 2 seed thì p nhỏ nhất có thể đạt là 0,5, và mức tăng mAP chỉ khoảng 0,003. Kết luận tôi tin được là **"WSD hơn baseline cùng chiều ở cả hai seed, nhưng mức hơn nhỏ và 2 seed chưa đủ để chứng minh"**. Đây chưa phải bằng chứng rằng WSD tốt hơn trong trường hợp tổng quát. Muốn chắc hơn, cần ít nhất 5 seed để tính CI bootstrap.

Baseline: base
Cấu hình chốt: wsd

## 6. Ngưỡng

Ngưỡng được chọn trên **val** của run chốt `wsd_s0` bằng `tools/calibrate.py` với quy tắc mặc định **F1 lớn nhất**. Nguồn: `runs/wsd_s0/threshold.json`. Kết quả được so với ngưỡng mặc định 0,25 của thư viện:

| Ngưỡng (val, wsd_s0) | Precision | Recall |
|---|---:|---:|
| **0,41 (F1 lớn nhất, đã dùng cho test)** | 0,896 | 0,667 |
| 0,25 (mặc định thư viện) | 0,790 | 0,710 |
| khoảng 0,20 (recall ≥ 0,72, đọc từ đường cong val) | khoảng 0,74 | khoảng 0,72 |

![Precision, recall và F1 theo ngưỡng trên val của wsd_s0](runs/wsd_s0/threshold.png)

**Nhận xét trung thực.** Ngưỡng F1 làm recall *thấp hơn* mặc định 0,25, tức là mô hình bỏ sót nhiều hơn. Điều này đi ngược ưu tiên "bỏ sót đắt hơn báo nhầm" ở mục 1. Ngoài ra F1 gần như phẳng trong đoạn ngưỡng 0,30–0,42 (0,760–0,765), nên việc chọn 0,41 không có lý do mạnh. Tôi nhận ra điều này trước khi đo test và định chọn lại ngưỡng theo quy tắc `--rule recall --target 0.72`. Tuy nhiên ô calibrate chưa được chạy lại, nên test đã được đo với ngưỡng F1 0,41. Để không dùng test làm val thứ hai, tôi **không** chọn lại ngưỡng rồi đo test thêm lần nữa.

**Khuyến nghị cho người dùng ở mục 1:** dùng ngưỡng khoảng **0,20**. Ngưỡng này được chọn trên val, với recall khoảng 0,72 và precision khoảng 0,74: cứ khoảng 4 cảnh báo thì 1 cái là báo nhầm, đổi lại mô hình bỏ sót ít hơn. Con số này **chưa được đo trên test**.

## 7. Test (một lần)

Model đã chốt là `wsd_s0` (`runs/wsd_s0/weights/best.pt`), ngưỡng 0,4104 lấy từ `threshold.json`. Test được đo **1 lần** theo `runs/TEST_LOG.txt`: `2026-12-04 08:02:47  wsd_s0 threshold=0.4104`.

| Split | mAP50–95 | mAP50 | Precision | Recall |
|---|---:|---:|---:|---:|
| val (200 ảnh) | 0,520 | 0,742 | 0,896* | 0,667* |
| **test (200 ảnh)** | **0,525** | **0,737** | **0,862** | **0,673** |

\* Precision và recall trên val ở cùng ngưỡng 0,41, lấy từ `threshold.json`. mAP không phụ thuộc ngưỡng.

Test gần như bằng val: mAP50–95 cao hơn 0,005, precision thấp hơn 0,03, recall cao hơn 0,006. Chênh lệch này nằm trong mức dao động của một tập 200 ảnh. Hiện tượng "winner's curse" (test thấp hơn val vì cấu hình được chọn đúng lúc may trên val) không thấy rõ ở đây. Lý do có thể là WSD chỉ hơn baseline một chút, nên phần "may" bị mang theo cũng nhỏ. Precision trên test thấp hơn val, nghĩa là ngưỡng chọn trên val không chuyển nguyên sang test. Đây là thêm một lý do để kiểm tra lại ngưỡng trên dữ liệu thật khi triển khai.

## 8. Hạn chế và bước tiếp

- **Ít seed.** So sánh ghép cặp chỉ có 2 seed, p nhỏ nhất có thể là 0,5. Mức hơn của WSD (khoảng 0,003 mAP) chưa được chứng minh.
- **Val bị chọn nhiều lần.** 200 ảnh val đã được dùng để chọn trong 7 cấu hình (3 kỹ thuật, 3 giá trị LR, baseline) và để chọn ngưỡng. Kết quả val vì vậy có thể lạc quan hơn thật.
- **Ngưỡng đã test không khớp ưu tiên ở mục 1** (xem mục 6). Ngưỡng khuyến nghị 0,20 chưa có số đo trên test.
- **Chia tập theo ảnh, không theo nguồn.** Các cảnh gần giống nhau có thể nằm ở cả train và val/test. Bộ dữ liệu có cả ảnh tạo sinh. Recall ở đây là trung bình của 12 lớp, chưa phải recall riêng của lớp `no_helmet`.
- **Phép thử LP-FT** đổi cùng lúc hai yếu tố (đóng băng và LR giai đoạn 2 thấp hơn 10 lần). Lưới LR chỉ có 3 điểm, mỗi điểm 1 seed.

**Nếu có thêm 20 giờ GPU:** chạy ≥ 5 seed cho base và wsd để có CI bootstrap. Thử `yolo26s` vì mô hình chưa overfit. Thử train dài hơn (60 epoch) với WSD. Chọn lại ngưỡng theo recall trên một tập val mới. **Nếu có thêm 500 ảnh có nhãn:** ưu tiên ảnh từ công trường và camera khác, chia theo nguồn, rà lại nhãn nhập nhằng (như ảnh 390 ở mục 3), và đo riêng recall của `no_helmet`.

## 9. Cách chạy lại

Môi trường: Google Colab, Tesla T4, Python 3.13.16, torch 2.14.1+cu130, Ultralytics 8.4.226. Cách nhanh nhất là chạy [notebooks/n20_colab.ipynb](notebooks/n20_colab.ipynb) từ trên xuống. Ô 4b chứa phần sàng lọc LR. Các lệnh tương đương, chạy từ thư mục gốc:

```sh
python -m pip install -r requirements.txt
python tools/prepare_data.py --source construction-ppe
COMMON="data=data/construction-ppe/data.yaml epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002"
for s in 0 1; do
  python tools/train.py --name base_s$s $COMMON seed=$s
  python tools/train.py --name wsd_s$s --schedule wsd --decay 0.2 $COMMON seed=$s
done
python tools/train.py --name hsv_s0 $COMMON seed=0 hsv_v=0.6
python tools/train.py --name lpft_s0 --lpft 10 --freeze-layers 10 $COMMON seed=0
for lr in 1:0.001 3:0.003 5:0.005; do
  python tools/train.py --name wsdlr${lr%%:*}_s0 --schedule wsd --decay 0.2 $COMMON seed=0 lr0=${lr#*:}
done
for r in base_s0 base_s1 wsd_s0 wsd_s1 hsv_s0 lpft_s0 wsdlr1_s0 wsdlr3_s0 wsdlr5_s0; do
  python tools/evaluate.py runs/$r --data data/construction-ppe/data.yaml
done
python tools/plots.py runs/base_s0
python tools/plots.py runs/base_s0 runs/wsd_s0 runs/hsv_s0 runs/lpft_s0 --bars --out runs/val_bars.png
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric recall
python tools/calibrate.py runs/wsd_s0
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml --split test --final
```

Lặp lại đúng seed sẽ cho số gần giống, nhưng có thể lệch khoảng ±0,005 do tính không tất định của GPU.

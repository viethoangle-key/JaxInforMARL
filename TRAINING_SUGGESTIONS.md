# Coverage RL từ thay đổi reward ở B đến các thử nghiệm B1–G7

Phân tích ban đầu ngày 17/12/2026. Cập nhật B1 và G1 ngày 18/12/2026, G2 và thời gian train ngày 19/12/2026. Cập nhật G4, G6, A7 và kế hoạch G7 ngày 20/12/2026.

## Mục lục

- [Định nghĩa các cấu hình](#định-nghĩa-các-cấu-hình)
- [Artifact và experiment](#artifact-và-experiment)
- [1. Tôi đã đổi gì trước khi train đến B?](#1-tôi-đã-đổi-gì-trước-khi-train-đến-b)
- [2. B học được gì trên Mini?](#2-b-học-được-gì-trên-mini)
- [3. Vì sao policy khó chuyển sang kích thước khác?](#3-vì-sao-policy-khó-chuyển-sang-kích-thước-khác)
- [4. Từ B1 đến G7, mỗi thử nghiệm trả lời câu hỏi nào?](#4-từ-b1-đến-g7-mỗi-thử-nghiệm-trả-lời-câu-hỏi-nào)
- [5. G1 giúp được gì sau khi train lại?](#5-g1-giúp-được-gì-sau-khi-train-lại)
- [6. Train G2 hay G1 8M?](#6-train-g2-hay-g1-8m)
- [7. G3, G5 và hướng train tiếp theo](#7-g3-g5-và-hướng-train-tiếp-theo)
- [8. G4, G6 và A7 trên Large](#8-g4-g6-và-a7-trên-large)
- [9. CPU hay GPU cho eval và train?](#9-cpu-hay-gpu-cho-eval-và-train)
- [10. Train G7 trên hai notebook](#10-train-g7-trên-hai-notebook)
- [Phụ lục A. Kết quả eval ban đầu trên layout 0](#phụ-lục-a-kết-quả-eval-ban-đầu-trên-layout-0)
- [Phụ lục B. Tái lập số liệu](#phụ-lục-b-tái-lập-số-liệu)
- [Phụ lục C. Câu hỏi gốc](#phụ-lục-c-câu-hỏi-gốc)

## Định nghĩa các cấu hình

| Mã | Cờ Python | Thay đổi |
|---|---|---|
| B | Mặc định | Phạt theo số ô còn lại và va chạm. Sau khi phủ hết, đội nhận thưởng mỗi bước đến hết episode train. |
| B1 | `--b1` | Khi chạm biên, triệt tiêu thành phần vận tốc hướng ra ngoài. |
| G1 | `--g1` | Chuẩn hóa XY theo arena, vận tốc theo tốc độ tối đa và goal tương đối theo kích thước ô. |
| G2 | `--g2` | Chuẩn hóa vị trí tương đối và độ dài cạnh trong graph theo kích thước ô, vận tốc tương đối theo tốc độ tối đa. |
| G3 | `--g3` | Thêm embedding phân biệt robot và vật cản vào node của GAT. |
| G4 | `--g4` | Dùng actor MLP sau GAT trong cả train và eval. Critic vẫn dùng GRU. |
| G5 | `--g5` | Critic nhận $X_{\mathrm{agg}}$, trung bình các embedding GAT của robot trong cùng environment. |
| G6 | `--g6 N` | Reset GRU của actor mỗi N quyết định trong từng episode, cả train và eval. Giữ nguyên critic và GAE. |
| G7 | `--g7 K` | Giới hạn độ dài từng vector goal G1 ở K ô tại đầu vào actor khi train và eval. |

Có thể kết hợp các cờ Python theo điều kiện ở mục 4. Trong [train.sh](scripts/train.sh) và [eval.sh](scripts/eval.sh), `--exp-name b1`, `g1`, `g2` lần lượt bật B1, B1 + G1, B1 + G1 + G2. Từ G3, mỗi tên chỉ thêm các mã được ghi vào nền B1 + G1 + G2. Ví dụ `g3-g5` bật G3 và G5, actor vẫn dùng GRU. Thêm `--g4` để tắt GRU của actor hoặc `--g6 4` để reset sau mỗi 4 quyết định.

[A1–A7](#64-a1a7-kiểm-tra-điều-gì-trên-cùng-checkpoint) là các phép thử lúc eval trên checkpoint đã train.

## Artifact và experiment

| Artifact | Experiment | Arena train | H | Budget | W&B run |
|---|---|---|---:|---:|---|
| v177 | A · chưa eval | Small | 100 | 2M | `em0wmw32` |
| v183 | B | Mini | 100 | 2M | `qutqqfbx` |
| v191 | B | Mini | 60 | 2M | `lpawkh51` |
| v197 | B | Mini | 50 | 2M | `2xiyaik7` |
| v208 | B | Mini | 50 | 4M | `5m8g17yc` |
| v214 | B | Mini | 30 | 2M | `xpkqdzdv` |
| v225 | B | Mini | 20 | 4M | `me7zrvqc` |
| v241 | B1 | Mini | 50 | 4M | `odxiy1bq` |
| v253 | B1 + G1 | Mini | 50 | 4M | `hzdfoakc` |
| v278 | B1 + G1 | Mini | 50 | 8M dự kiến | `mr7j35t6` |
| v283 | B1 + G1 + G2 | Mini | 50 | 4M | `wu5jfbgf` |
| v294 | B1 + G1 + G2 + G3 | Mini | 50 | 4M | `djvxhwb0` |
| v305 | B1 + G1 + G2 + G3 + G5 | Mini | 50 | 4M | `uw8fp4qi` |
| v306 | B1 + G1 + G2 + G3 + G4 | Mini | 50 | 4M | `ubar5f7c` (offline) |
| v307 | B1 + G1 + G2 + G3 + G6-4 | Mini | 50 | 4M | `3xfje58w` (offline) |

H là giới hạn bước mỗi episode. Run v278 bị gián đoạn ở khoảng 7,46M bước theo log. v177 là `coverage-v1.4-defaultStaticObs-smallMaxSteps100`. Các thư mục `v208-b1`, `v214-b1` và `v225-b1` chứa kết quả eval lại weight B với B1 bật, không có run train riêng.

**Ưu tiên G4 làm baseline.** Trên Large, v306 hoàn thành 38/40 lượt. v307 tăng từ 26 lên 39 khi bật A7-1. [Mục 8](#8-g4-g6-và-a7-trên-large) so thêm số va chạm và thời gian trên cùng layout.

**Trên Large stochastic, reset GRU mỗi bước giúp v283 hoàn thành 17/20 layout, so với 2/20 ở baseline.** Số lần đụng vật cản cũng tăng. Mục 6.4 trình bày cách kiểm tra ảnh hưởng của bộ nhớ GRU và tần suất ra quyết định.

**Sau khi train lại, B1 + G1 hoàn thành 16/20 layout Nano và 18/20 Small ở chế độ deterministic.** B1 đạt lần lượt 0/20 và 12/20. Trên Mini, B1 vẫn hoàn thành nhiều layout hơn. Trên Large, cả hai đều hết giờ ở cả 20 layout. Mục 5 so sánh hai run.

**Ở B, policy đã học được cách phủ bản đồ Mini. Khó khăn xuất hiện khi đổi kích thước môi trường.** v208 hoàn thành 92,48% episode trong 50 PPO updates cuối khi train trên Mini với giới hạn 50 bước. Khi eval deterministic cũng với 50 bước, v208 hoàn thành 19/20 layout Mini. Sang Small, dù được 100 bước và có cùng ngân sách di chuyển tính theo ô, v208 chỉ hoàn thành 1/20.

Có hai câu hỏi cần tách riêng. Trên Mini, giới hạn số bước quyết định nhiều đến tỷ lệ hoàn thành. Khi chuyển sang bản đồ khác, cả dữ liệu actor nhận được lẫn quãng đường robot đi được sau mỗi action đều thay đổi. Trace cho thấy robot kẹt biên trên Nano và va chạm lặp trên Small. Chưa xác định được mỗi yếu tố đóng góp bao nhiêu vào số lượt thất bại.

## 1. Tôi đã đổi gì trước khi train đến B?

Ở v1.2, team được thưởng khi phủ thêm ô (`new_cells`) và khi robot tới goal. Robot chưa tới goal bị phạt theo khoảng cách. Episode kết thúc ngay khi phủ hết bản đồ hoặc hết giờ.

Từ v1.3, tôi muốn cả đội ưu tiên phủ hết bản đồ càng sớm càng tốt. Trong tài liệu này, tôi gọi cấu hình sau các thay đổi này là **B** (mốc đối chứng B0). Trong [environment](envs/coverage_mpe_env.py), tôi đã đổi cách tính reward và thời điểm kết thúc episode như sau.

- Bỏ phần thưởng cộng trực tiếp theo số ô mới phủ và phần thưởng riêng khi từng robot đến goal.
- Giảm mức phạt khi gần hoàn thành bằng cách bỏ hẳn hạng phạt theo distance. Mỗi bước chưa xong, mỗi robot nhận −5 × số ô reachable chưa phủ / tổng số ô (`num_cells`). Với 25 ô, còn 5 ô thì mất 1 điểm mỗi bước, còn 1 ô thì mất 0,2 điểm.
- Từ bước phủ hết đầu tiên, mỗi robot nhận +15 mỗi bước. Các robot vẫn hoạt động đến `max_steps`. Trong training, phủ hết được ghi nhận là thành công, còn `done` chỉ bật khi hết giờ.
- Mỗi robot vẫn mất 5 điểm cho mỗi obstacle shape nó chạm, kể cả sau khi phủ hết.

Với 25 ô, khi còn một ô, đứng yên 10 bước mất 2 reward. Một lần va chạm mất 5. Nếu hoàn thành sớm hơn một bước, phần thưởng có thể tăng 15,2 khi thay một bước còn một ô bằng một bước hoàn thành. Reward đã khuyến khích hoàn thành sớm. Vấn đề với horizon ngắn là policy rất ít gặp trạng thái thành công. Ô gần nhất theo Euclid cũng có thể ở sau vật cản và cần đi vòng.

## 2. B học được gì trên Mini?

### 2.1. Kết quả của sáu run

Cả 6 run có cùng seed 1, grid 5 × 5, arena 0,25 × 0,25 m, robot radius 0,005 m, collision penalty −5, 3 robot, 32 env và 128 bước mỗi rollout. Dữ liệu lấy từ 50 PPO updates cuối. Các metric theo episode được tính theo số episode kết thúc mỗi update. Bước hoàn thành chỉ tính các episode thành công.

| Artifact và log | Max steps | Train | Hoàn thành | Phủ | Ô còn | Bước hoàn thành |
|---|---:|---:|---:|---:|---:|---:|
| [v183](output/wandb/v183/wandb_newitch123-lab_JaxInforMARL_qutqqfbx.csv) | 100 | 2M | 16,70% | 90,76% | 2,12 | 76,16 |
| [v191](output/wandb/v191/wandb_newitch123-lab_JaxInforMARL_lpawkh51.csv) | 60 | 2M | 6,31% | 87,37% | 2,90 | 49,88 |
| [v197](output/wandb/v197/wandb_newitch123-lab_JaxInforMARL_2xiyaik7.csv) | 50 | 2M | 12,04% | 90,41% | 2,20 | 41,91 |
| [v208](output/wandb/v208/wandb_newitch123-lab_JaxInforMARL_5m8g17yc.csv) | 50 | 4M | **92,48%** | **99,52%** | **0,11** | 36,12 |
| [v214](output/wandb/v214/wandb_newitch123-lab_JaxInforMARL_xpkqdzdv.csv) | 30 | 2M | 21,69% | 92,29% | 1,77 | 27,47 |
| [v225](output/wandb/v225/wandb_newitch123-lab_JaxInforMARL_me7zrvqc.csv) | 20 | 4M | 2,21% | 82,31% | 4,07 | 19,00 |

| Artifact | Return | Entropy | Explained variance | Critic grad norm | Obstacle hits/episode |
|---|---:|---:|---:|---:|---:|
| v183 | −84,81 | 0,504 | 0,517 | 500 | 2,15 |
| v191 | −93,24 | 0,545 | 0,722 | 175 | 1,46 |
| v197 | −66,91 | 0,572 | 0,571 | 155 | 1,03 |
| v208 | 133,16 | 0,309 | 0,452 | 1.014 | 2,90 |
| v214 | −49,91 | 0,322 | 0,598 | 94 | 0,71 |
| v225 | −47,16 | 0,201 | 0,899 | 35 | 0,14 |

v225 có critic dự đoán khá tốt và ít va chạm trong 20 bước. v208 có gradient critic lớn nhất trước clipping và completion cao nhất. So sánh policy nên ưu tiên completion, coverage, thời gian và số va chạm tại cùng deadline. Return và số lần va chạm tích lũy phụ thuộc độ dài episode.

### 2.2. Policy có chỉ học vừa kịp timeout?

v208 tiếp tục cải thiện sau 2M steps.

| Updates v208 | Hoàn thành | Phủ | Bước khi thành công | Return |
|---|---:|---:|---:|---:|
| 0–49 | 0,02% | 41,62% | 1,00 (một episode) | −176,76 |
| 388–437 | 9,52% | 88,26% | 43,44 | −77,50 |
| 438–487 | 20,87% | 91,88% | 42,55 | −59,32 |
| 600–649 | 56,81% | 96,35% | 41,04 | 5,92 |
| 876–925 | 90,43% | 99,37% | 37,12 | 119,50 |
| 926–975 | 92,48% | 99,52% | 36,12 | 133,16 |

Từ khoảng 2M tới 4M steps, v208 vừa hoàn thành thường xuyên hơn vừa hoàn thành nhanh hơn. v197 và v208 cùng horizon 50 nhưng khác cả lịch giảm learning rate vì lịch này phụ thuộc tổng số updates.

v225 chỉ thành công 226/10.240 episode cuối. Trung bình 19 bước chỉ mô tả 226 episode đó. Các lượt cần hơn 20 bước bị loại khỏi thống kê thời gian. Actor không nhận trực tiếp step hay max_steps. GRU có thể học thông tin thời gian gián tiếp, nhưng chưa có bằng chứng policy chủ động chờ timeout.

### 2.3. Vì sao v225 train chỉ đạt 2,21% mà eval lại nhanh nhất?

Đã kiểm tra 12 CSV × 40 lượt = 480 lượt, gồm 3 checkpoint × 4 kích thước × 20 layout × 2 chế độ. Mỗi cặp dùng cùng ID layout và cùng số ô reachable. D là `pi.mode()`, S là `pi.sample()` với một chuỗi khóa cố định cho mỗi layout. Đây là 240 cặp, trong đó nhiều checkpoint dùng lại cùng layout. 24 trace/GIF chạy lại layout 0, không cộng vào mẫu benchmark.

Từ cùng các rollout Mini, đếm lại số lần hoàn thành trước hoặc đúng mốc H. Cách này phù hợp với implementation hiện tại vì actor không được truyền H và environment không đổi dynamics theo H.

| Checkpoint | H train | Xong trong H (D / S) | Xong trong 50 | Xong trong 100 |
|---|---:|---:|---:|---:|
| v208 | 50 | 19 / 18 | 19 / 18 | 20 / 20 |
| v214 | 30 | 7 / 6 | 19 / 19 | 19 / 20 |
| v225 | 20 | 0 / 0 | 20 / 18 | 20 / 20 |

v225 có 2,21% completion khi train với H=20 nhưng hoàn thành 20/20 layout Mini trong 50 bước ở chế độ D. Hiệu ứng này giải thích vì sao so sánh train completion giữa các horizon dễ dẫn tới chọn sai checkpoint. Policy có thể tiếp tục khám phá sau thời điểm mà training luôn reset.

Ở cùng H=100 trên Mini, số bước trung bình của các lượt thành công D / S lần lượt là 34,8 / 36,9 (v208), 33,1 / 37,2 (v214), 30,8 / 33,0 (v225). v225 là lựa chọn đầu tiên để kiểm tra tiếp trên Mini. Chưa thể quy kết ưu thế này cho H=20 vì số bước train, lịch giảm learning rate và số episode cũng khác.

## 3. Vì sao policy khó chuyển sang kích thước khác?

### 3.1. Một action đưa robot đi được bao xa?

Giá trị `distance` trong log chỉ dùng cho debug. Đây là khoảng cách từ vị trí sau khi đi đến goal đã chọn trước action. [get_observation()](envs/coverage_mpe_env.py) đưa vào actor sáu số `[x, y, vx, vy, gx, gy]`, với cả vị trí và goal ở dạng tuyệt đối. Đổi biến debug sẽ không làm thay đổi policy. Hai vector [0.792, 0.620, 0.534] và [0.183, 0.052, 0.145] thuộc hai trạng thái khác nhau, nên chưa đủ làm bằng chứng nhân quả.

Có hai thay đổi đồng thời khi scale. Độ lớn tọa độ vào network thay đổi, và số lần ra quyết định để đi qua một ô cũng thay đổi. Với vận tốc tối đa 0,15 m/s và dt=0,1 s, đặt c là cell resolution, α = vmax × dt / c.

| Đại lượng | Nano | Mini | Small | Large |
|---|---:|---:|---:|---:|
| Arena (m) | 0,05² | 0,25² | 0,5² | 5,4 × 6 |
| Grid | 5 × 5 | 5 × 5 | 5 × 5 | 7 × 8 |
| c (m) | 0,01 | 0,05 | 0,1 | 0,8 |
| α (ô/action tối đa) | 1,5 | 0,30 | 0,15 | 0,01875 |
| Bước/ô ở tốc độ tối đa | 0,67 | 3,33 | 6,67 | 53,33 |
| Sensing và communication radius theo ô | 200 | 40 | 20 | 2,5 |
| Robot radius theo ô | 0,1 | 0,1 | 0,1 | 0,0125 |

**Đối chứng cùng ngân sách di chuyển.** Mini 50 bước và Small 100 bước đều cho phép đi tối đa 15 chiều rộng ô mỗi robot. Cả hai có 23 ô reachable trên cả 20 layout, robot radius bằng 0,1 ô và sensing toàn bản đồ. Tuy nhiên, D giảm từ 19 → 1, 19 → 2 và 20 → 8 lượt thành công tương ứng v208, v214, v225. Vì vậy chỉ tăng số bước tỷ lệ với c chưa đủ. Cần tách ảnh hưởng của tọa độ, quán tính và tần suất quyết định.

Large đồng thời thay đổi grid, số obstacle cells, tỷ lệ kích thước robot và phạm vi quan sát. Sensing 2 m bao trùm toàn Mini nhưng chỉ khoảng 2,5 ô trên Large. Mini chưa huấn luyện cho trường hợp có nhiều ô UNSCANNED. Việc goal chỉ là ô chưa phủ gần nhất theo Euclid cũng không đảm bảo đường thẳng tới đó đi được.

### 3.2. Kết quả trên 20 layout mỗi môi trường

Giới hạn eval là 25 bước trên Nano, 100 trên Mini và Small, 2.000 trên Large. Mỗi cột ghi hai giá trị theo thứ tự deterministic (D) rồi stochastic (S), mỗi chế độ chạy 20 lượt. Ví dụ, 8 / 13 nghĩa là D hoàn thành 8/20 và S hoàn thành 13/20.

Thời gian tính bằng giây mô phỏng tới khi phủ hết, chỉ lấy lượt thành công. Hits và khoảng dừng dài nhất là trung bình trên toàn bộ 20 lượt của từng chế độ. Khoảng dừng đếm số bước liên tiếp không phủ thêm ô. Dấu — nghĩa là không có lượt thành công.

| Env | v | Xong /20 | Phủ % | Giây | Hits vật cản | Hits biên | Khoảng dừng |
|---|---|---:|---:|---:|---:|---:|---:|
| Nano | 208 | 0 / 0 | 26,7 / 46,5 | — | 0,7 / 1,4 | 72,4 / 69,3 | 18,6 / 13,3 |
| Nano | 214 | 0 / 0 | 27,0 / 27,2 | — | 0,7 / 1,0 | 72,4 / 72,4 | 18,5 / 18,4 |
| Nano | 225 | 0 / 0 | 17,6 / 27,2 | — | 2,5 / 2,3 | 71,6 / 71,5 | 22,0 / 16,3 |
| Mini | 208 | 20 / 20 | 100 / 100 | 3,48 / 3,69 | 1,2 / 2,3 | 6,7 / 10,7 | 5,2 / 5,5 |
| Mini | 214 | 19 / 20 | 99,8 / 100 | 3,31 / 3,72 | 1,0 / 1,7 | 2,6 / 4,7 | 6,7 / 6,7 |
| Mini | 225 | **20 / 20** | 100 / 100 | **3,08 / 3,30** | 0,15 / 0,10 | 2,4 / 2,65 | 5,25 / 5,85 |
| Small | 208 | 1 / 1 | 78,0 / 82,4 | 8,30 / 4,70 | 34,1 / 9,8 | 42,1 / 29,7 | 41,2 / 34,3 |
| Small | 214 | 2 / 5 | 80,9 / 91,1 | 5,65 / 6,20 | 32,2 / 17,8 | 36,3 / 21,3 | 30,7 / 24,5 |
| Small | 225 | **8 / 13** | 87,4 / **95,0** | 7,50 / 7,98 | 58,2 / 37,6 | 48,1 / 15,5 | 31,2 / 17,9 |
| Large | 208 | 0 / 0 | 19,7 / **37,8** | — | 1.237 / 895 | 1.587 / 1.331 | 1.761 / 1.146 |
| Large | 214 | 0 / 0 | 15,6 / 31,7 | — | 474 / 697 | 1.432 / 2.641 | 1.820 / 1.321 |
| Large | 225 | 0 / 0 | 9,4 / 20,6 | — | 755 / 1.049 | 1.724 / 1.939 | 1.885 / 1.537 |

Một hit được đếm theo robot và bước. Một robot đẩy liên tục vào cùng obstacle có thể tạo hàng trăm hit. Boundary hit là bước bị clip ở biên mà không bị obstacle dừng trước. Một bước có thể tạo 3 boundary hits. Đồng hồ mô phỏng cộng giá trị lớn nhất của quãng đường thực đi / tốc độ mỗi bước. Khi cả đội đứng yên, đồng hồ có thể không tăng. Vì vậy cần xem cả steps và seconds, đặc biệt khi bị kẹt.

### 3.3. Sampling giúp thoát một số tình huống kẹt

- **Small.** Tổng số lượt thành công tăng từ 11/60 lên 19/60. Riêng [v225](output/benchmark/v225/v225_small.csv), 6 layout thành công cả hai cách, 7 chỉ S, 2 chỉ D và 5 đều thất bại. So sánh trên cùng layout cho thấy có lợi và có hại tùy tình huống. Thời gian trung bình S cao hơn không đủ để kết luận S chậm hơn do tập lượt thành công khác nhau.
- **Large.** Với v208, S tăng coverage trên 16/20 layout, giảm trên 2 và giữ nguyên trên 2. Với v214 tỷ lệ tương ứng là 18/1/1, v225 là 9/0/11. Không có lượt nào hoàn thành. Trên v214 và v225, S còn làm tăng số obstacle hits trung bình.
- **Nano.** S cải thiện coverage v208 gần 20 điểm phần trăm nhưng vẫn có trung bình 69,3 lần chạm biên trên tối đa 75 lượt hành động của robot. Đổi cách chọn action chưa giải quyết được vấn đề vật lý ở scale này.
- **Mini.** Cả ba policy đều có thời gian hoàn thành trung bình D thấp hơn S trên tập thành công. Với v208 và v225, cả hai chế độ đều thành công trên đủ 20 layout.

### 3.4. Trace trên layout 0 giải thích được gì?

1. **Xác nhận kẹt biên.** [v208 Nano D](output/logs/v208/v208_log-nano-debug-agents.txt) có 73/75 lượt robot bị clip ở biên. 63 lượt có displacement bằng 0 theo độ chính xác log dù velocity đầu bước khác 0. Ví dụ bước 25, agent 2 ở x=0,049 m, xác suất RIGHT 0,99851 và displacement bằng 0. [Environment](envs/coverage_mpe_env.py) clip displacement nhưng vẫn giữ thành phần velocity hướng ra ngoài nếu không gặp obstacle. Đây là cơ chế cụ thể cần kiểm tra bằng thí nghiệm sửa velocity.
2. **Xác nhận va chạm lặp.** [v214 Small D](output/logs/v214/v214_log-small-debug-agents.txt) có 94 obstacle hits. [Cùng layout với S](output/logs/v214/v214_log-small-debug-agents-stochastic.txt) giảm còn 15, nhưng chỉ phủ thêm một ô (16 lên 17/23). Sampling giúp thoát một số hành động lặp, chưa đủ để đảm bảo hoàn thành.
3. **Layout 0 không đại diện Large.** Cả 6 trace Large ở layout 0 đều có 0 obstacle hits, trong khi trung bình trên 20 layout dao động từ 474 đến 1.237 hits. Không thể loại trừ va chạm chỉ dựa trên GIF đầu tiên. Trace của cả 6 lượt Large vẫn thấy đủ 2 robot khác ở mọi bước, nên không thể giải thích các ca này bằng mất kết nối robot. Chưa có dữ liệu từng robot cho 19 layout còn lại.
4. **GRU và GAT.** Ở layout 0 deterministic, mean hidden-state norm từ Mini sang Large tăng 3,26 → 6,55 (v208), 2,34 → 6,97 (v214), 2,19 → 7,11 (v225). Mean graph-embedding norm tương ứng 0,73 → 0,79, 0,65 → 0,55, 0,47 → 0,38. Chưa có bằng chứng GAT đồng loạt tăng biên độ. Norm GRU lớn hơn có thể liên quan tới input hoặc rollout dài hơn. Cần so sánh cùng số bước đầu và phân phối activation trước khi kết luận GRU bão hòa.
5. **Sai khác khi chạy lại.** Ba cặp Large có boundary hits ở CSV và trace lần lượt là 5.051/5.053 (v208 D), 642/648 (v214 D), 737/733 (v225 S). Chưa xác định nguyên nhân. CSV và trace chạy riêng. Nếu cần so sánh chính xác từng bước, hãy ghi action và metric trong cùng rollout. Các thống kê 20 layout ở đây lấy từ CSV.

## 4. Từ B1 đến G7, mỗi thử nghiệm trả lời câu hỏi nào?

### B1. Robot có thoát kẹt nếu sửa vận tốc ở biên?

Khi robot đâm chéo vào tường, B giữ cả phần vận tốc hướng xuyên qua tường dù vị trí đã bị chặn. B1 đưa thành phần đó về 0 và giữ vận tốc dọc tường. Có thể bật thay đổi này bằng `--b1`.

[Đối chiếu B và B1 với cùng weight cũ](output/compare-versions/history/b-vs-b1.csv) cho thấy ở trace v208 Nano D, số lần vận tốc còn hướng ra ngoài sau khi chạm biên giảm từ 70 xuống 0. Tuy vậy, robot vẫn có thể tiếp tục chọn action đẩy vào tường. Trung bình trên 20 layout, số lần chạm biên chỉ giảm từ 72,4 xuống 67,15.

| Env | v208 B → B1 | v214 B → B1 | v225 B → B1 |
|---|---:|---:|---:|
| Nano | 0 / 0 → 0 / 0 | 0 / 0 → 0 / 0 | 0 / 0 → 0 / 0 |
| Mini | 20 / 20 → 20 / 20 | 19 / 20 → 20 / 20 | 20 / 20 → 20 / 20 |
| Small | 1 / 1 → 1 / 1 | 2 / 5 → 2 / 6 | 8 / 13 → 9 / 13 |
| Large | 0 / 0 → 0 / 0 | 0 / 0 → 0 / 0 | 0 / 0 → 0 / 0 |

Mỗi cặp vẫn là số lượt thành công D / S trên 20 layout. B1 sửa được sai lệch vận tốc trong trace, nhưng riêng thay đổi này chưa giúp weight cũ hoàn thành Nano hay Large. Mục 5 dùng hai policy đã train lại với B1.

### G1 và G2. Actor có hiểu cùng một tình huống ở hai kích thước khác nhau?

**G1** chuẩn hóa vị trí theo kích thước arena, vận tốc theo tốc độ tối đa và thay tọa độ goal tuyệt đối bằng vector từ robot đến goal tính theo ô. Chẳng hạn, goal cách robot một ô về bên phải sẽ có vector (1, 0) trên cả Mini và Small, dù khoảng cách thật là 0,05 m và 0,1 m. G1 đã có trong code qua `--g1`. Graph vẫn dùng đơn vị vật lý.

**G2** áp dụng cùng cách quy đổi cho vị trí tương đối, vận tốc tương đối và khoảng cách trên cạnh của graph. Nếu G1 giúp actor hiểu goal nhưng thông tin về robot và vật cản vẫn phụ thuộc đơn vị mét, so sánh G2 với G1 sẽ cho biết chuẩn hóa graph có giúp thêm hay không.

Khối đầu minh họa G1 với `N_NEAREST_UNEXPLORED = 1` và sáu chiều input. Khối sau minh họa G2, bật bằng `--g2` khi train và eval v283.

```python
# Normalize coordinates and velocity at the network input.
xy = positions / self.arena
vel = velocities / self.entity_max_speed[:self.num_agents, None]
goal_delta = (goals[:, 0] - positions) / self.cell_resolution
obs = jnp.concatenate([xy, vel, goal_delta], axis=-1)

# Compute visibility in meters before scaling graph features.
relative_xy = relative_xy / self.cell_resolution
relative_velocity = relative_velocity / self.entity_max_speed[0]
edges = edges / self.cell_resolution
```

Giữ physics, sensing và collision detection ở đơn vị mét. Khi đổi representation, visualization phải đổi goal về tọa độ thật. Weight cũ dù load được có thể hiểu sai input mới. Khi thêm α hoặc entity embedding cần train lại với shape tương ứng. Nếu train một scale duy nhất, α là hằng số nên không giúp policy học cách thích nghi.

### G3. Actor có phân biệt được robot đứng yên với vật cản?

Thêm entity type vào embedding của mỗi node trong actor GAT. So với G2, theo dõi số lần va chạm và độ dài chuỗi action lặp khi gặp vật cản, nhất là trên Small.

Trong [GraphStackedMultiHeadAttention](model/actor_critic_rnn.py), G3 nối embedding của entity type vào đặc trưng vị trí và vận tốc trước khi tính attention. Khi tắt G3, GAT bỏ qua entity type. Appendix E.2 gợi ý kiểm tra sensing radius theo quy mô chuyển động của agent.

### G4. Actor có cần GRU để tránh vật cản?

G4 bỏ GRU của actor ngay từ lúc train và giữ nguyên GRU của critic. A2 và A4 vẫn chạy actor GRU đã train, chỉ reset bộ nhớ khi eval. So hai run có cùng cấu hình ngoài G4 trên cùng layout để kiểm tra completion, số lần va chạm và thời gian phủ hết bản đồ.

### G5. Critic có dự đoán tốt hơn khi dùng embedding của cả đội?

[Critic mặc định](model/actor_critic_rnn.py) cộng đặc trưng node trước khi đưa qua mạng. Hai bố trí vật cản khác nhau có thể cho cùng tổng vị trí tương đối. G5 dùng GAT của actor để tổng hợp thông tin lân cận cho từng robot trước, rồi lấy trung bình theo robot như InforMARL §3.3.

$$
X_{\mathrm{agg}} = \frac{1}{N} \sum_{i=1}^{N} x_{\mathrm{agg}}^{(i)}
$$

[MAPPO](algorithm/marl_ppo.py) tính riêng từng environment trước khi shuffle minibatch. Critic dùng lại embedding với `stop_gradient`, nên chỉ actor loss cập nhật GAT. So `g3` với `g3-g5` ở cùng budget để đo ảnh hưởng của G5.

### G6. Giới hạn bộ nhớ ngay khi train có giúp actor theo goal?

`--g6 N` và `--actor-reset-interval N` tương đương. Với N = 4, actor bắt đầu từ hidden state ban đầu ở quyết định 1, 5, 9… của từng episode. [MAPPO](algorithm/marl_ppo.py) lưu cùng reset mask cho rollout và lúc PPO tính lại log-probability. Mốc reset không phụ thuộc ranh giới batch, không kết thúc episode và không cắt GAE. Critic vẫn giữ lịch sử đến cuối episode.

G4 và G6 loại trừ nhau. Với `--exp-name g3 --g6 4 --max-steps 4M`, tên run là `coverage-b1-g1-g2-g3-g6-4-4m`. Khi eval checkpoint G6, truyền lại đúng N. A2 hoặc A4 có thể ghi đè chu kỳ này để thử độ nhạy. A4 trên v294 chỉ đổi cách chạy actor đã train, nên kết quả đó chưa cho biết G6 sẽ học tốt đến đâu.

### G7. Actor có học tốt hơn nếu giới hạn khoảng cách goal từ đầu?

`--g7 K` cần `--g1`. Với mỗi vector goal dài hơn K ô, actor giữ hướng và rút độ dài về K. Goal gần hơn giữ nguyên. G7 và A7 dùng cùng phép tính trong [actor](model/actor_critic_rnn.py). G7 áp dụng cả khi thu rollout, tính lại xác suất trong PPO và eval. A7 dùng riêng để thử trên weight cũ. Chỉ chọn một trong hai. Trace vẫn ghi goal thật.

### Các hướng chưa triển khai

- **Multi-scale training**. Giữ grid 5 × 5, thay đổi kích thước ô và eval ở các kích thước chưa gặp.
- **Sensing và communication**. Thay đổi từng bán kính trên cùng grid để tách ảnh hưởng của vùng nhìn và trao đổi bản đồ.
- **Tiến độ và thời gian**. Thử thêm tỷ lệ ô còn lại và tỷ lệ thời gian đã dùng vào critic. G5 hiện chỉ nhận $X_{\mathrm{agg}}$.

### Phạm vi áp dụng của InforMARL

[InforMARL](output/InfoMARL.pdf) §3.2 dùng vị trí và vận tốc ego trong hệ toàn cục, goal tương đối, đặc trưng tương đối và entity type cho các node. §3.3 dùng mean pooling trên biểu diễn đã tổng hợp của các agent cho critic. §4.3 và Table 2 kiểm tra chuyển giữa số lượng agent khác nhau trên 100 episode mỗi scenario. Appendix B.2 định nghĩa Coverage là N agent chiếm N goal với linear sum assignment. Bài toán phủ mọi ô reachable cần theo dõi lịch sử bản đồ. Paper chưa chứng minh transfer qua các kích thước vật lý như ở đây.

## 5. G1 giúp được gì sau khi train lại?

### 5.1. Trên Mini, B1 + G1 học nhanh hơn ở nửa đầu

[Run B1](output/wandb/v241/wandb_newitch123-lab_JaxInforMARL_odxiy1bq_config.json) và [run B1 + G1](output/wandb/v253/wandb_newitch123-lab_JaxInforMARL_hzdfoakc_config.json) cùng train trên Mini với seed 1, H=50 và 976 PPO updates (3.997.696 bước). Mỗi mốc dưới đây lấy 50 updates gần nhất, tương ứng 4.096 episode. Số bước chỉ tính trên các episode hoàn thành.

| Run | Hoàn thành ~2M | Hoàn thành ~4M | Bước ~4M | Va chạm/episode ~4M | Return ~4M |
|---|---:|---:|---:|---:|---:|
| B1 · `odxiy1bq` | 39,60% | 92,75% | 35,60 | 3,07 | 145,63 |
| B1 + G1 · `hzdfoakc` | 85,42% | 92,48% | 31,15 | 4,37 | 207,45 |

Đến cuối train, B1 hoàn thành nhiều hơn 11 episode (3.799 so với 3.788). B1 + G1 về đích sớm hơn trung bình 4,45 bước trong các lượt thành công nên có thêm bước nhận thưởng sau khi phủ hết. Điều này giúp giải thích vì sao return cao hơn dù tỷ lệ hoàn thành gần bằng nhau và số va chạm tăng.

### 5.2. Khi đổi kích thước arena

Theo nhãn [benchmark](output/benchmark/v241/), B1 dùng v241 và B1 + G1 dùng v253. CSV ghi phiên bản artifact, còn config ghi run ID. Việc ghép hai nguồn dựa trên tên cấu hình và thứ tự checkpoint khi eval. Mỗi ô ghi số layout hoàn thành trên 20 layout chung ở hai chế độ deterministic / stochastic.

| Arena | Giới hạn bước | B1 | B1 + G1 |
|---|---:|---:|---:|
| Nano | 25 | 0 / 0 | 16 / 16 |
| Mini | 50 | 19 / 20 | 18 / 19 |
| Mini | 100 | 20 / 20 | 18 / 19 |
| Small | 100 | 12 / 15 | 18 / 19 |
| Large | 2.000 | 0 / 0 | 0 / 0 |

Dòng Mini 50 đếm các lượt phủ hết trong 50 bước đầu của benchmark 100 bước. Thêm 50 bước giúp B1 hoàn thành nốt một layout deterministic. Cả ba lượt thất bại của B1 + G1 trên Mini vẫn còn một ô khi hết giờ.

- **Nano.** Ở chế độ deterministic, số lần chạm biên trung bình giảm từ 68,3 xuống 22,6 mỗi lượt. Số lần đụng vật cản tăng từ 1,6 lên 5,1.
- **Small.** Trên 12 layout cả hai cùng hoàn thành ở chế độ deterministic, thời gian mô phỏng trung bình giảm từ 7,22 xuống 5,59 giây. Ở chế độ stochastic, con số tương ứng là 7,57 và 5,52 giây trên 14 layout. Tính cả 20 layout, số lần đụng vật cản trung bình giảm từ 19,05 xuống 8,50 (D) và từ 13,25 xuống 2,25 (S).
- **Large.** Coverage trung bình tăng từ 12,5% lên 56,5% (D) và từ 21,7% lên 72,5% (S). Dù vậy, ở chế độ D, số lần chạm biên tăng từ 820 lên 2.629 mỗi lượt. Chưa có lượt nào phủ hết để so sánh thời gian.

Mỗi cấu hình mới có một seed train. G1 thay đổi đồng thời vị trí, vận tốc và cách biểu diễn goal. Chưa thể quy phần cải thiện cho riêng khoảng cách tới goal.

## 6. Train G2 hay G1 8M?

### 6.1. Trên Mini, return tăng dù loss gần như giữ nguyên

Cả ba run dùng B1 và G1. Chỉ v283 dùng thêm G2. [Run dài](output/wandb/v278/wandb_newitch123-lab_JaxInforMARL_mr7j35t6.csv) bị gián đoạn sau 1.821 trên 1.952 updates dự kiến, tương đương khoảng 7,46 triệu bước, kết thúc ở v278. Bảng train lấy 50 updates cuối có log của từng run.

| Run | Total loss | Return | Hoàn thành | Bước khi xong | Va chạm/episode | Explained variance |
|---|---:|---:|---:|---:|---:|---:|
| [G1 · 4M](output/wandb/v253/wandb_newitch123-lab_JaxInforMARL_hzdfoakc.csv) | 492,90 | 207,45 | 92,48% | 31,15 | 4,37 | 0,655 |
| [G1 · ~7,46M](output/compare-versions/v253-v278/training.csv) | 503,73 | 234,83 | 92,80% | 29,95 | 3,33 | 0,720 |
| [G2 · 4M](output/wandb/v283/wandb_newitch123-lab_JaxInforMARL_wu5jfbgf.csv) | 495,73 | 230,36 | 92,24% | 29,96 | 2,78 | 0,707 |

Ở cùng 4M bước, G2 hoàn thành sớm hơn G1 trung bình 1,19 bước trong các lượt thành công và giảm khoảng 36% số va chạm mỗi episode. Cả hai đều giúp tăng return theo cách tính ở mục 1. Chênh lệch tỷ lệ hoàn thành chỉ 0,24 điểm phần trăm, nghiêng về G1.

Trong [MAPPO](algorithm/marl_ppo.py#L805), total loss là tổng loss của actor và critic. Ở G2, value loss trung bình là 495,731, gần bằng toàn bộ total loss 495,726. Để chọn policy, tôi ưu tiên tỷ lệ hoàn thành, thời gian và va chạm trên cùng layout. Hai run G1 còn khác nhau về lịch giảm learning rate vì mỗi run đặt tổng số updates khác nhau.

### 6.2. v278 phủ được nhiều hơn trên Large nhưng va chạm nhiều hơn

Số lượt hoàn thành trên 20 layout mỗi chế độ, theo thứ tự D / S. Giới hạn bước giữ như mục 3.2.

| Arena | v253 · G1 | v278 · G1 | v283 · G2 |
|---|---:|---:|---:|
| Nano | 16 / 16 | 11 / 13 | 17 / 19 |
| Mini | 18 / 19 | 18 / 19 | 20 / 19 |
| Small | 18 / 19 | 19 / 20 | 20 / 19 |
| Large | 0 / 0 | 2 / 3 | 1 / 2 |

Trên Large, [v278 và v283](output/compare-versions/v278-v283/saved.csv) không cùng hoàn thành layout nào trong từng chế độ. Vì thế chưa thể so thời gian về đích theo cặp. v278 hoàn thành nhiều hơn một layout mỗi chế độ, nhưng trung bình đụng vật cản nhiều gấp 5,3 lần v283 ở chế độ D.

| Large · D / S | v253 | v278 | v283 |
|---|---:|---:|---:|
| Coverage trung bình | 56,5% / 72,5% | 74,6% / 77,8% | 66,0% / 69,5% |
| Chạm biên/lượt | 2.629 / 1.772 | 1.027 / 936 | 1.484 / 1.213 |
| Đụng vật cản/lượt | 420 / 346 | 986 / 509 | 186 / 229 |
| Layout có ít nhất 1.000 bước liên tiếp không phủ thêm ô | 19 / 12 | 10 / 6 | 18 / 12 |

Cột v253 lấy từ [lần chạy cùng v278](output/compare-versions/v253-v278/original.csv). Trong [lần chạy cùng v283](output/compare-versions/v253-v283/original.csv), coverage stochastic của v253 là 72,3%. Cả hai lần đều không hoàn thành layout Large nào.

### 6.3. Vì sao agent 0 vẫn đi tìm ô đồng đội đã phủ?

[GIF](output/gifs/v283/coverage-b1-g1-g2-v253-v283_coverage-rl-large-debug-agents-stochastic.gif) tô màu theo `state.maps[0]`, bản đồ riêng của agent 0. Mỗi robot chọn goal gần nhất từ bản đồ của mình. [Environment](envs/coverage_mpe_env.py#L240) cập nhật `state.covered` ngay khi bất kỳ robot nào đi qua ô reachable. Reward dùng số ô còn lại trên bản đồ chung này. Một ô vẫn màu cyan trong GIF có thể đã được tính cho cả đội.

Trong [trace v283 Large stochastic, layout 0](output/logs/v283/coverage-b1-g1-g2-v253-v283_log-large-debug-agents-stochastic.txt), agent 0 thấy đồng đội lần cuối ở bước 216. Đến bước 1.906, agent 2 đi vào ô có tâm (2,8 m, 0,4 m). Agent 0 vẫn chọn ô đó đến bước 2.000. Khi hết giờ, cả đội còn 4 ô. Mỗi robot nhận −5 × 4 / 56 ≈ −0,357 ở bước cuối vì không có va chạm với vật cản.

| Trong 2.000 bước | Agent 0 | Agent 1 | Agent 2 |
|---|---:|---:|---:|
| Bước không thấy robot khác | 1.784 | 1.609 | 1.642 |
| Bước cuối thấy đồng đội | 216 | 946 | 946 |
| Bước nhắm tới ô đội đã đi qua, ước tính | 94 | 991 | 0 |
| Chạm biên | 1.369 | 466 | 11 |

Để ước tính hàng thứ ba, tôi lấy `position + goal_delta` ở đầu mỗi bước rồi đối chiếu ô chứa goal với các ô từng chứa vị trí của ba robot đến thời điểm đó. Cách này có thể bỏ sót ô robot đi xuyên qua giữa hai lần ghi vị trí.

Agent 0 đã kẹt gần góc dưới bên phải từ trước khi agent 2 tới ô đó. Trong [trace v253 cùng layout](output/logs/v253/coverage-b1-g1-4m-v253-v278_log-large-debug-agents-stochastic.txt), cả ba robot luôn thấy ít nhất một đồng đội mà vẫn còn 41 ô khi hết giờ. Bản đồ chậm cập nhật giải thích được một số goal trùng lặp. Một layout chưa đủ để kết luận mất liên lạc gây ra phần lớn timeout.

### 6.4. A1–A7 kiểm tra điều gì trên cùng checkpoint?

Trên Large stochastic, [kết quả v283](output/compare-versions/v283-v283-a1-v283-a2-v283-a3/comparison.csv) cho thấy A1 hoàn thành 0/20 layout, baseline 2/20, A2 17/20 và A3 4/20. A2 giúp robot phủ hết bản đồ thường xuyên hơn, nhưng số lần đụng vật cản trung bình tăng từ 230 lên 535 mỗi lượt. Tôi muốn kiểm tra xem giữ lại một phần lịch sử GRU có giảm va chạm mà vẫn giữ được tỷ lệ hoàn thành cao hay không.

A1–A6 loại trừ nhau. Có thể chạy A7 riêng hoặc kết hợp A1. Giữ nguyên trọng số, layout, khóa sampling, reward, sensing, graph và giới hạn bước vật lý.

| Cờ | Thay đổi so với baseline |
|---|---|
| `--eval-a1` | Chia sẻ bản đồ toàn đội, giữ graph trong phạm vi 2 m. |
| `--eval-a2` | Reset hidden state của GRU trước mỗi quyết định. |
| `--eval-a3` | Giữ action trong 16 bước vật lý trên mọi arena. |
| `--eval-a4 N` | Reset GRU sau mỗi N quyết định. Thử N bằng 4, 8, 16 và 32. Với N = 1, A4 tương đương A2. |
| `--eval-a5 K` | Nhân hidden state trước đó với K trước mỗi quyết định. Thử K bằng 0,5 và 0,9. |
| `--eval-a6` | Tính số bước giữ action theo kích thước ô, lấy Mini (0,05 m) làm mốc. |
| `--eval-a7 K` | Giới hạn độ dài vector goal của G1 ở K ô, giữ nguyên hướng và các goal gần hơn. K là số nguyên dương. |

A4 giữ nguyên lịch sử giữa hai lần reset. A5 giảm dần ảnh hưởng của lịch sử ở mỗi lần cập nhật. So cả hai với A2 và baseline trên cùng layout, ưu tiên completion, số lần đụng vật cản và chuỗi bước dài nhất không phủ thêm ô.

A6 dùng `max(1, round(cell_resolution / 0.05))`, tương ứng 1, 1, 2 và 16 bước trên Nano, Mini, Small và Large. Vì vậy A6 giống baseline trên Nano và Mini, giống A3 trên Large. **Small là arena duy nhất có mức repeat mới** trong bốn arena này. A3 và A6 vẫn cập nhật vị trí, va chạm và bản đồ mỗi bước vật lý. Trên Large, 2.000 bước tương ứng tối đa 125 quyết định. Trong trace, `decision_step` ghi bước actor tính xác suất action.

Nếu đã có kết quả A1–A3, bắt đầu từ vòng lặp A4. Thêm `--trace` khi cần GIF và log layout 0.

```bash
for flag in --eval-a1 --eval-a2 --eval-a3; do
    bash scripts/eval.sh benchmark 283 --exp-name g2 "$flag" --trace
done

for n in 4 8 16 32; do
    bash scripts/eval.sh benchmark 283 --exp-name g2 --eval-a4 "$n"
done

for k in 0.5 0.9; do
    bash scripts/eval.sh benchmark 283 --exp-name g2 --eval-a5 "$k"
done

bash scripts/eval.sh benchmark 283 --exp-name g2 --eval-a6

python3 scripts/compare_versions.py 283 283-a1 283-a2 283-a3 \
    283-a4-4 283-a4-8 283-a4-16 283-a4-32 \
    283-a5-0.5 283-a5-0.9 283-a6
```

## 7. G3, G5 và hướng train tiếp theo

**G3 là nền cho hai run v306 và v307.** [Benchmark Large](output/compare-versions/v294-v294-a1-v294-a2-v294-a4-4-v305-v305-a1-v305-a2-v305-a4-4/comparison.csv) dùng cùng 20 layout cho deterministic và stochastic. Mỗi ô dưới đây ghi số lượt hoàn thành theo thứ tự D / S, mỗi chế độ tối đa 20.

| Checkpoint | Default | A1 | A2 | A4-4 |
|---|---:|---:|---:|---:|
| v294 · G3 | 3 / 3 | 4 / 3 | 18 / 17 | **18 / 19** |
| v305 · G3 + G5 | 4 / 9 | 4 / 10 | 4 / 12 | 5 / 9 |

Trên v294, A4-4 giảm số lần chạm vật cản trung bình từ 477 của A2 xuống 278 mỗi lượt. [Trace A2 deterministic](output/logs/v294-a2/v294-a2_log-large-debug-agents.txt) cho thấy robot 0 chọn RIGHT và đứng yên 509 bước liên tiếp dù đội vẫn hoàn thành. Khi so G4 và G6, cần xem cả va chạm lặp và thời gian trên các layout cùng hoàn thành. Các kết quả v294 và v305 chỉ có một seed train cho mỗi cấu hình.

### Vì sao thử A7 trước khi đổi reward?

A1 tăng tổng completion trên Large từ 19/80 lên 21/80. Hai chế độ dùng lại cùng layout. Trên layout 0 stochastic của v305, số robot-step nhắm tới ô đội đã phủ giảm từ 3.303 trong [trace gốc](output/logs/v305/v305_log-large-debug-agents-stochastic.txt) xuống 0 trong [trace A1](output/logs/v305-a1/v305-a1_log-large-debug-agents-stochastic.txt), ước tính theo cách ở mục 6.3. Cả hai vẫn dừng ở 48/50 ô từ bước 796 đến timeout. Trong 1.204 bước cuối với A1, goal luôn ở phía dưới nhưng cả ba robot đều chọn UP nhiều hơn DOWN.

Ở cùng layout, v294 A4-4 chưa gặp goal xa hơn 2,57 ô trước khi hoàn thành. v305 A1 gặp goal xa tới 6,09 ô. Robot bị kẹt cũng có thể khiến goal ở xa lâu hơn. A7 kiểm tra giả thuyết về khoảng cách trên checkpoint hiện có bằng cách đưa `delta / max(1, norm(delta) / K)` vào actor. Trace và GIF vẫn hiển thị goal thật. Map, sensing, reward và cách tính coverage giữ nguyên.

Trên Large, A7-1 nâng v294 từ 3/3 lên 18/15 và v305 từ 4/9 lên 8/19 (D/S). Với v294, A7-2 chỉ đạt 4/3. Hiệu quả phụ thuộc cả K lẫn checkpoint. Tạm giữ reward và cách tính coverage để thử G7.

```bash
# Eval trên hai checkpoint cũ, giữ CSV riêng theo K.
for v in 294 305; do
    exp=g3
    if [[ $v == 305 ]]; then exp=g3-g5; fi
    for k in 1 2; do
        bash scripts/eval.sh benchmark "$v" --exp-name "$exp" --eval-a7 "$k"
        bash scripts/eval.sh benchmark "$v" --exp-name "$exp" --eval-a1 --eval-a7 "$k"
    done
    bash scripts/eval.sh compare "$v" "$v-a7-1" "$v-a7-2" "$v-a1" "$v-a1-a7-1" "$v-a1-a7-2"
done

# Train trên hai máy, cùng budget và critic.
bash scripts/train.sh --exp-name g3 --g4 --max-steps 4M
bash scripts/train.sh --exp-name g3 --g6 4 --max-steps 4M

# Thay V4 và V6 bằng số artifact tương ứng.
bash scripts/eval.sh benchmark V4 --exp-name g3 --g4 --trace
bash scripts/eval.sh benchmark V6 --exp-name g3 --g6 4 --trace
bash scripts/eval.sh compare 294 294-a2 294-a4-4 V4 V6-g6-4
```

**Lưu ý về trace.** Trên Large deterministic layout 0 của v305 A2, CSV ghi timeout ở 41/50 ô nhưng trace hoàn thành ở bước 1.556. Bảng dùng CSV. Chưa xác định nguyên nhân sai khác giữa hai lần chạy.

## 8. G4, G6 và A7 trên Large

[60 CSV](output/benchmark) có đủ 2.400 lượt, gồm 15 cấu hình × 4 arena × 20 layout × 2 chế độ. [Bảng so sánh chính](output/compare-versions/v306-v306-a7-2-v307-g6-4-v307-g6-4-a7-1-v307-g6-4-a1-a7-1/comparison.csv) tách từng arena. Trên Large, D và S đều tính trên 20 layout. Giây mô phỏng chỉ tính lượt hoàn thành. Số lần chạm vật cản và biên là trung bình trên cả 40 lượt, gồm cả timeout. Cột cuối cộng cả bốn arena.

| Actor | Eval | D/S | Giây | Vật cản | Biên | Tổng /160 |
|---|---|---:|---:|---:|---:|---:|
| v306 G4 | Gốc | 19/19 | 101,4 | 105,6 | 80,5 | 158 |
| | A7-1 | 17/19 | 97,8 | 32,2 | 56,8 | 156 |
| | A7-2 | 19/19 | 98,3 | 46,5 | 24,9 | 158 |
| | A1 | 18/19 | 96,5 | 99,7 | 91,3 | 157 |
| | A1 + A7-1 | 19/20 | 96,3 | 8,8 | 42,7 | 159 |
| | A1 + A7-2 | 19/19 | 96,4 | 48,9 | 23,1 | 158 |
| v307 G6-4 | Gốc | 14/12 | 101,0 | 180,8 | 268,4 | 143 |
| | A7-1 | 20/19 | 101,2 | 47,1 | 5,3 | 159 |
| | A7-2 | 16/15 | 106,2 | 213,2 | 142,8 | 150 |
| | A1 | 15/12 | 98,3 | 203,1 | 229,7 | 144 |
| | A1 + A7-1 | 20/20 | 99,9 | 46,9 | 0,6 | 160 |
| | A1 + A7-2 | 19/15 | 103,2 | 192,6 | 98,2 | 153 |
| | Bỏ reset định kỳ | 14/16 | 113,0 | 379,6 | 367,4 | 145 |
| | A2 | 15/13 | 103,3 | 251,3 | 389,5 | 141 |
| | A4-8 | 15/13 | 108,1 | 108,7 | 309,5 | 142 |

**G4 + A7-2 giảm va chạm.** Cả hai lần eval đều trượt layout 18 ở D và S. Số lần chạm vật cản giảm 56%, chạm biên giảm 69%. Trung vị chạm vật cản vẫn bằng 0, còn giá trị lớn nhất giảm từ 2.190 xuống 1.090. Lợi ích tập trung ở những lượt kẹt lâu. Chỉ 17/38 lượt hoàn thành nhanh hơn.

**G6 + A7-1 cứu thêm 13 lượt**, giữ đủ 26 lượt đã thành công và chỉ còn trượt S ở layout 14. Trên 26 lượt chung, thời gian giảm từ 101,0 xuống 97,6 giây. A1 chia sẻ map toàn cục giúp hoàn thành nốt lượt cuối. Với A1 riêng, G6 chỉ tăng từ 26 lên 27. Chưa có cơ sở quy phần lớn timeout cho communication hay đổi reward phạt biên.

Hai cấu hình dùng map cục bộ tốt nhất cùng hoàn thành 37 lượt. Trên nhóm này, G4 + A7-2 mất 98,8 giây và chạm vật cản 19,4 lần, G6 + A7-1 mất 100,3 giây và chạm 27,5 lần. Mỗi actor mới có một seed train. Hai chế độ dùng lại cùng layout và ta đã dùng chính các layout này để chọn K. Chênh lệch một lượt chưa đủ để xếp hạng.

## 9. CPU hay GPU cho eval và train?

**Dùng CPU cho eval tuần tự trên máy này và giữ GPU cho train trong lúc chờ đo đối chứng.** [evaluate_coverage](envs/coverage_mpe_env.py) chạy từng layout, mỗi bước gọi actor rồi gọi hàm step đã JIT. Python đọc `new_cells` để đếm bước kẹt và `done` để dừng. Với ba robot, thời gian gọi kernel và đợi dữ liệu từ GPU về CPU có thể lớn hơn thời gian tính. JIT từng hàm vẫn để vòng lặp này ở Python.

Ước theo chênh lệch mtime giữa CSV Small và Large, v307 G6-4 mất 175,9 giây, G6-4 + A4-8 mất 29,3 giây. Cả hai chạy 54.257 bước vật lý. Hai script hiện đặt CPU, CSV không ghi backend, và hai cấu hình reset khác nhau. Khoảng thời gian này gồm cả khởi động Python và biên dịch. Chưa thể quy tỷ lệ chênh lệch cho phần cứng.

[MAPPO](algorithm/marl_ppo.py) dùng `vmap` cho 32 môi trường, gom 128 bước bằng `lax.scan`, rồi chạy 4 epoch PPO có backprop. Mỗi update có 4.096 bước môi trường, tương ứng 12.288 quyết định robot. GPU có nhiều việc song song hơn. Callback ghi log và lưu checkpoint vẫn tốn thời gian.

Hai run T4 có 976 update mỗi run. Bảng dùng 100 update cuối từ W&B offline. Completion tính theo số episode kết thúc, bước tính trên episode thành công, return và loss lấy trung bình theo update. Runtime tính tới log cuối.

| Run | Completion | Bước | Return | Total loss | Runtime |
|---|---:|---:|---:|---:|---:|
| G4 | 97,67% | 29,39 | 261,3 | 362,7 | 22m29s |
| G6-4 | 94,74% | 30,63 | 231,3 | 452,2 | 38m57s |

Để đo train trên máy local, chạy cùng seed và cùng config trong hai process mới. So thời gian giữa các update sau khi compile và cả thời gian toàn lệnh. Dùng tên run mới nếu chạy lại.

```bash
for backend in cpu cuda,cpu; do
    JAX_PLATFORMS=$backend python3 -c 'import jax; print(jax.default_backend(), jax.devices())'
    time JAX_PLATFORMS=$backend PYTHONUNBUFFERED=1 python3 algorithm/coverage_ppo.py \
        --static-obs --train-only --wandb-mode offline --run-name "timing-${backend%%,*}" \
        --b1 --g1 --g2 --g3 --g4 --seed 2 --coverage-updates 50 \
        --coverage-arena 0.25 0.25 --coverage-cell-resolution 0.05 \
        --coverage-robot-radius 0.005 --coverage-max-steps 50
done
```

## 10. Train G7 trên hai notebook

Chạy [overnight.sh](scripts/overnight.sh) sau khi activate virtualenv. Mỗi notebook dùng một GPU, W&B offline, Mini 4M mỗi run. Giữ lại cả `wandb/` và `saved_actor/`. Thời gian ước theo T4 ở mục 9, chưa đo chi phí G7.

| Notebook | Lệnh | Run | Ước tính |
|---|---|---:|---:|
| G4 | `bash scripts/overnight.sh g4` | G4 + G7-2 (1, 2, 3), G4 gốc (2, 3), G6-4 + G7-2 (2), G4 + G7-1 (2) | 2h54 |
| G6 | `bash scripts/overnight.sh g6` | G6-4 + G7-1 (1, 2), G6-4 gốc (2), G6-4 + G7-2 (1), G4 + G7-1 (1) | 2h58 |

Số trong ngoặc là seed. Hai notebook chạy các cấu hình ưu tiên trước và chia nhau các run đối chứng để cân thời gian. Dùng lại v306 và v307 cho baseline seed 1. Cả hai kiến trúc đều có đủ baseline, G7-1 và G7-2 cho seed 1 và 2. Seed 3 kiểm tra thêm G4 + G7-2 với baseline cùng seed.

So từng seed theo ba cách. Chạy baseline gốc, bật A7 trên chính baseline, rồi eval weight train G7 cùng K. So completion trước, tiếp theo là va chạm kể cả timeout và thời gian trên các lượt cùng hoàn thành. Chỉ giữ G7 nếu train lại có lợi so với bật A7 lúc eval. Sau khi chọn cấu hình, kiểm tra trên layout mới.

```bash
# Ví dụ với G4 seed 2 và K = 2. Đổi tên run thành số artifact nếu đã upload.
export JAX_PLATFORMS=cpu
base=coverage-b1-g1-g2-g3-g4-seed2-4m
bash scripts/eval.sh benchmark "$base" --exp-name g3 --g4
bash scripts/eval.sh benchmark "$base" --exp-name g3 --g4 --eval-a7 2
bash scripts/eval.sh benchmark coverage-b1-g1-g2-g3-g4-g7-2-seed2-4m --exp-name g3 --g4 --g7 2
```

## Phụ lục A. Kết quả eval ban đầu trên layout 0

Mỗi ô ghi bước phủ hết lần đầu hoặc số ô còn lại khi timeout. Số trong ngoặc là obstacle hits tới thời điểm đó. [Script](scripts/eval.sh) đặt Mini 100 bước cho cả 6 checkpoint.

| Artifact | Nano · 25 | Mini · 100 | Small · 100 | Large · 2000 |
|---|---:|---:|---:|---:|
| v183 | Còn 20 (0) | Còn 5 (1) | Còn 10 (2) | Còn 41 (0) |
| v191 | Còn 20 (0) | Còn 1 (1) | Còn 10 (1) | Còn 43 (0) |
| v197 | Còn 19 (0) | Xong 81 (0) | Còn 10 (1) | Còn 43 (0) |
| v208 | Còn 16 (0) | Xong 32 (0) | Còn 5 (5) | Còn 49 (0) |
| v214 | Còn 19 (0) | Xong 37 (1) | Còn 7 (94) | Còn 47 (0) |
| v225 | Còn 17 (0) | Xong 35 (0) | Xong 73 (19) | Còn 49 (0) |

- [v214 Nano](output/logs/v214/v214_log-nano.txt) còn 19 ô từ bước 4. Từ bước 5–25, distance giữ nguyên ở độ chính xác log. [GIF](output/gifs/v214/v214_coverage-rl-nano.gif) cho thấy robot dồn về biên phải.
- [v214 Small](output/logs/v214/v214_log-small.txt) ngừng phủ thêm ô sau bước 49. Robot 0 chạm 46 lần từ bước 55–100. Robot 2 chạm 48 lần. [GIF](output/gifs/v214/v214_coverage-rl-small.gif) cho thấy hai robot sát obstacle.
- [v214 Large](output/logs/v214/v214_log-large.txt) chỉ phủ 3 ô. 1.944 bước cuối không có ô mới, chuỗi distance làm tròn lặp với chu kỳ 16 trong 235 bước cuối. Điều này gợi ý chuyển động lặp.
- [v225 Mini](output/gifs/v225/v225_coverage-rl-mini.gif) và [v225 Small](output/gifs/v225/v225_coverage-rl-small.gif) cùng còn 6 ô ở bước 20 và 40 tương ứng. Thời điểm hoàn thành là 35 và 73, tỷ lệ 2,09 gần tỷ lệ cell resolution 2. Kết quả trên 20 layout ở mục 3 cho thấy v225 D chỉ hoàn thành 8/20 lượt Small.

## Phụ lục B. Tái lập số liệu

### Sắp xếp dữ liệu cũ một lần

Kiểm tra [migrate_output.sh](scripts/migrate_output.sh) rồi chạy `bash scripts/migrate_output.sh` từ thư mục gốc. Các link dữ liệu trong tài liệu dùng đường dẫn sau khi chuyển. Script giữ tên file gốc và xếp theo artifact trong `output/benchmark/`, `output/wandb/`, `output/logs/` và `output/gifs/`. Các file chưa đủ bộ và trace dở nằm trong `output/archive/`.

Ví dụ với v283 và cặp v253, v283

```text
output/
├── benchmark/v283/                 4 CSV, mỗi arena một file
├── wandb/v283/                     history và config
├── logs/v283/                      8 trace
├── gifs/v283/                      8 GIF
└── compare-versions/v253-v283/      saved.csv, original.csv, training.csv
```

Trong mỗi cặp, `saved.csv` là bảng cũ theo version, `original.csv` là bảng theo tên experiment nếu có. So sánh lại sẽ ghi `comparison.csv` riêng. Với v283 Large, CSV hiện có cho coverage D / S là 65,9% / 68,8%, khác bảng cũ 66,0% / 69,5% ở mục 6. Số lượt hoàn thành vẫn là 1 / 2.

v253 có ba lần eval. So với v241 hoặc v283, script đọc bản trong `v253/with-v241/` hoặc `v253/with-v283/`. Các cặp khác dùng bản trong `v253/` từ lần eval cùng v278.

### Train và eval một run

Kích hoạt môi trường trước khi chạy. Chọn `--exp-name` trong `b1`, `g1`, `g2`, `g3`, `g4`, `g5`, `g3-g5` theo [bảng định nghĩa](#định-nghĩa-các-cấu-hình). Dùng cùng cấu hình khi train và eval. `--max-steps` chọn ngân sách train 2M, 4M hoặc 8M, tương ứng 488, 976 hoặc 1.952 updates. Mini vẫn giới hạn 50 bước mỗi episode.

```bash
bash scripts/train.sh --exp-name g3-g5 --max-steps 4M
```

Tên run và thư mục checkpoint là `coverage-b1-g1-g2-g3-g5-4m`. Sau khi có artifact, thay VERSION và RUN_ID bằng số version và ID run. Chỉ benchmark version mới. Bỏ `--trace` nếu chỉ cần CSV.

```bash
bash scripts/eval.sh benchmark VERSION --exp-name g3-g5 --layouts 20 --trace
python3 scripts/export_wandb_runs.py --version VERSION newitch123-lab/JaxInforMARL/RUN_ID
python3 scripts/compare_versions.py 283 VERSION
python3 scripts/eval_metrics.py --training 283 VERSION
```

### So sánh offline

Chạy `python3 scripts/compare_versions.py` để tổng hợp mọi version có đủ bốn arena vào [comparison.csv](output/compare-versions/all/comparison.csv). Script liệt kê các version thiếu benchmark rồi bỏ qua. Có thể truyền một hoặc nhiều version, chẳng hạn `python3 scripts/compare_versions.py 253 278 283`.

Với ba version trở lên, script dùng bản v253 mặc định. Cột `all_completed` đếm layout mà tất cả cùng hoàn thành. Các cột `paired_` tính thời gian trên tập chung này, còn `seconds_to_full` của từng version tính trên các lượt thành công riêng. Các lệnh sau đọc dữ liệu đã lưu, không cần GPU hay W&B.

```bash
python3 scripts/compare_versions.py 253 278
python3 scripts/compare_versions.py 253 283
python3 scripts/compare_versions.py 278 283
python3 scripts/eval_metrics.py --history
python3 scripts/eval_metrics.py --history --b1
python3 scripts/eval_metrics.py
```

[Training summary](output/compare-versions/history/coverage_training_summary.csv) dùng các cửa sổ 50 updates từ [W&B exports](output/wandb/). [Evaluation summary](output/compare-versions/history/coverage_evaluation_summary.csv) dùng 12 CSV và 24 trace. Các cột từ `layout0_boundary` trở đi chỉ đo layout 0 tới lần hoàn thành đầu tiên hoặc timeout. Displacement trong log làm tròn tới 5 chữ số thập phân.

## Phụ lục C. Câu hỏi gốc

> Tại sao config nào cũng đều ko optimise được thêm (chỉ học để barely reach max steps),
>
> Tại sao eval hầu như không thể scale đến các envs kích cỡ khác nhỏ hay lớn (trừ v225_coverage-rl-small)
>
> Sau đó suggest cách làm generic, ít hacky nhất để biến thành scalable như `output/InfoMARL.pdf` - any good suggestion from that paper or yourself, or my own suggestion. My own is: Since v214 not able to scale to small env or default env 5.4x6.0m: Maybe need scalable distance state, as Default distance~[0.792 0.620 0.534], mini distance~[0.183 0.052 0.145], and small env it keeps hitting obstacles, and nano env it gets stuck at corner?

> script đã chạy xong. hãy improve kết luận, và chép các câu `Phân tích 6 checkpoint Coverage RL` và câu hỏi hiện tại vào TRAINING_SUGGESTIONS.md

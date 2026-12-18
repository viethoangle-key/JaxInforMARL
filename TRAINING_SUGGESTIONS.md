# Coverage RL từ thay đổi reward ở B đến các thử nghiệm B1–G6

Phân tích ban đầu ngày 17/12/2026. Cập nhật B1 và G1 ngày 18/12/2026.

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
| [v183](output/wandb/wandb_newitch123-lab_JaxInforMARL_qutqqfbx.csv) | 100 | 2M | 16,70% | 90,76% | 2,12 | 76,16 |
| [v191](output/wandb/wandb_newitch123-lab_JaxInforMARL_lpawkh51.csv) | 60 | 2M | 6,31% | 87,37% | 2,90 | 49,88 |
| [v197](output/wandb/wandb_newitch123-lab_JaxInforMARL_2xiyaik7.csv) | 50 | 2M | 12,04% | 90,41% | 2,20 | 41,91 |
| [v208](output/wandb/wandb_newitch123-lab_JaxInforMARL_5m8g17yc.csv) | 50 | 4M | **92,48%** | **99,52%** | **0,11** | 36,12 |
| [v214](output/wandb/wandb_newitch123-lab_JaxInforMARL_xpkqdzdv.csv) | 30 | 2M | 21,69% | 92,29% | 1,77 | 27,47 |
| [v225](output/wandb/wandb_newitch123-lab_JaxInforMARL_me7zrvqc.csv) | 20 | 4M | 2,21% | 82,31% | 4,07 | 19,00 |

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

- **Small.** Tổng số lượt thành công tăng từ 11/60 lên 19/60. Riêng [v225](output/benchmarks/v225_small.csv), 6 layout thành công cả hai cách, 7 chỉ S, 2 chỉ D và 5 đều thất bại. So sánh trên cùng layout cho thấy có lợi và có hại tùy tình huống. Thời gian trung bình S cao hơn không đủ để kết luận S chậm hơn do tập lượt thành công khác nhau.
- **Large.** Với v208, S tăng coverage trên 16/20 layout, giảm trên 2 và giữ nguyên trên 2. Với v214 tỷ lệ tương ứng là 18/1/1, v225 là 9/0/11. Không có lượt nào hoàn thành. Trên v214 và v225, S còn làm tăng số obstacle hits trung bình.
- **Nano.** S cải thiện coverage v208 gần 20 điểm phần trăm nhưng vẫn có trung bình 69,3 lần chạm biên trên tối đa 75 lượt hành động của robot. Đổi cách chọn action chưa giải quyết được vấn đề vật lý ở scale này.
- **Mini.** Cả ba policy đều có thời gian hoàn thành trung bình D thấp hơn S trên tập thành công. Với v208 và v225, cả hai chế độ đều thành công trên đủ 20 layout.

### 3.4. Trace trên layout 0 giải thích được gì?

1. **Xác nhận kẹt biên.** [v208 Nano D](output/logs/v208_log-nano-debug-agents.txt) có 73/75 lượt robot bị clip ở biên. 63 lượt có displacement bằng 0 theo độ chính xác log dù velocity đầu bước khác 0. Ví dụ bước 25, agent 2 ở x=0,049 m, xác suất RIGHT 0,99851 và displacement bằng 0. [Environment](envs/coverage_mpe_env.py) clip displacement nhưng vẫn giữ thành phần velocity hướng ra ngoài nếu không gặp obstacle. Đây là cơ chế cụ thể cần kiểm tra bằng thí nghiệm sửa velocity.
2. **Xác nhận va chạm lặp.** [v214 Small D](output/logs/v214_log-small-debug-agents.txt) có 94 obstacle hits. [Cùng layout với S](output/logs/v214_log-small-debug-agents-stochastic.txt) giảm còn 15, nhưng chỉ phủ thêm một ô (16 lên 17/23). Sampling giúp thoát một số hành động lặp, chưa đủ để đảm bảo hoàn thành.
3. **Layout 0 không đại diện Large.** Cả 6 trace Large ở layout 0 đều có 0 obstacle hits, trong khi trung bình trên 20 layout dao động từ 474 đến 1.237 hits. Không thể loại trừ va chạm chỉ dựa trên GIF đầu tiên. Trace của cả 6 lượt Large vẫn thấy đủ 2 robot khác ở mọi bước, nên không thể giải thích các ca này bằng mất kết nối robot. Chưa có dữ liệu từng robot cho 19 layout còn lại.
4. **GRU và GAT.** Ở layout 0 deterministic, mean hidden-state norm từ Mini sang Large tăng 3,26 → 6,55 (v208), 2,34 → 6,97 (v214), 2,19 → 7,11 (v225). Mean graph-embedding norm tương ứng 0,73 → 0,79, 0,65 → 0,55, 0,47 → 0,38. Chưa có bằng chứng GAT đồng loạt tăng biên độ. Norm GRU lớn hơn có thể liên quan tới input hoặc rollout dài hơn. Cần so sánh cùng số bước đầu và phân phối activation trước khi kết luận GRU bão hòa.
5. **Sai khác khi chạy lại.** Ba cặp Large có boundary hits ở CSV và trace lần lượt là 5.051/5.053 (v208 D), 642/648 (v214 D), 737/733 (v225 S). Chưa xác định nguyên nhân. CSV và trace chạy riêng. Nếu cần so sánh chính xác từng bước, hãy ghi action và metric trong cùng rollout. Các thống kê 20 layout ở đây lấy từ CSV.

## 4. Từ B1 đến G6, mỗi thử nghiệm trả lời câu hỏi nào?

### B1. Robot có thoát kẹt nếu sửa vận tốc ở biên?

Khi robot đâm chéo vào tường, B giữ cả phần vận tốc hướng xuyên qua tường dù vị trí đã bị chặn. B1 đưa thành phần đó về 0 và giữ vận tốc dọc tường. Có thể bật thay đổi này bằng `--b1`.

[Đối chiếu B và B1 với cùng weight cũ](output/B1/comparison.csv) cho thấy ở trace v208 Nano D, số lần vận tốc còn hướng ra ngoài sau khi chạm biên giảm từ 70 xuống 0. Tuy vậy, robot vẫn có thể tiếp tục chọn action đẩy vào tường. Trung bình trên 20 layout, số lần chạm biên chỉ giảm từ 72,4 xuống 67,15.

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

Khối đầu minh họa G1 với `N_NEAREST_UNEXPLORED = 1` và sáu chiều input. Khối sau là đề xuất G2.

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

Trong [GraphStackedMultiHeadAttention](model/actor_critic_rnn.py), actor GAT lấy equivariant nodes nhưng bỏ qua non-equivariant nodes chứa entity type. Appendix E.2 gợi ý kiểm tra sensing radius theo quy mô chuyển động của agent.

### G4. Policy có học cách điều khiển khi kích thước ô thay đổi?

Trước tiên, train trên grid 5 × 5 với c lấy từ 0,025, 0,04, 0,05, 0,075 và 0,1 m. Giữ robot radius/c = 0,1 rồi eval thêm ở các giá trị c chưa gặp. Tiếp theo, thêm α vào observation và so với lần train đa kích thước vừa rồi. Hai lần chạy giúp tách lợi ích của việc gặp nhiều kích thước khỏi lợi ích của việc biết trước mỗi action đi được tối đa bao nhiêu ô.

Một đối chứng bổ sung là giữ cùng quãng đường tối đa theo ô giữa hai lần ra quyết định. Trên Large có thể thử lặp một action qua nhiều bước vật lý và dừng sớm khi có va chạm hoặc đổi goal. Trên Nano một bước đã đi được 1,5 ô, nên phải giảm dt điều khiển hoặc tốc độ để thử cùng α. Cần giữ giới hạn 0,15 m/s và báo cáo thời gian mô phỏng để tránh đánh đồng một quyết định với một bước vật lý.

### G5. Policy có phủ được bản đồ khi chỉ nhìn thấy vài ô?

Trên cùng grid, thử thay đổi sensing radius và communication radius trong khoảng 2–4 ô. Sau đó mới đổi grid và eval lại với bán kính thực tế 2 m. Theo dõi riêng tác động của vùng nhìn, số node và kích thước robot. Đây là những yếu tố cùng thay đổi khi chuyển từ Mini sang Large.

### G6. Critic có ước lượng tốt hơn khi biết tiến độ và thời gian?

Cùng còn một ô, đội có thể nhận thêm nhiều bước thưởng +15 nếu còn 30 bước, trong khi chỉ còn một cơ hội nhận thưởng nếu sắp hết giờ. Critic cần phân biệt hai tình huống này để dự đoán return.

[CriticRNN](model/actor_critic_rnn.py) mặc định bỏ qua `_w_s` và cộng đặc trưng node. Critic phải suy ra coverage và thời gian còn lại từ lịch sử. Đây là một giả thuyết giải thích gradient lớn, chưa được kiểm chứng bằng thí nghiệm tách biến. Nếu thêm hai đặc trưng `remaining / reachable.sum()` và `state.step / max_steps`, cần nối vào đầu vào thực sự của critic. Chỉ sửa world-state wrapper sẽ chưa đủ.

Thử riêng mean pooling và so sánh explained variance, gradient trước clipping và completion ở cùng deadline. Thay phép cộng bằng trung bình trên raw nodes khác với cách InforMARL lấy trung bình sau khi tổng hợp thông tin của từng agent.

### Phạm vi áp dụng của InforMARL

[InforMARL](output/InfoMARL.pdf) §3.2 dùng vị trí và vận tốc ego trong hệ toàn cục, goal tương đối, đặc trưng tương đối và entity type cho các node. §3.3 dùng mean pooling trên biểu diễn đã tổng hợp của các agent cho critic. §4.3 và Table 2 kiểm tra chuyển giữa số lượng agent khác nhau trên 100 episode mỗi scenario. Appendix B.2 định nghĩa Coverage là N agent chiếm N goal với linear sum assignment. Bài toán phủ mọi ô reachable cần theo dõi lịch sử bản đồ. Paper chưa chứng minh transfer qua các kích thước vật lý như ở đây.

## 5. G1 giúp được gì sau khi train lại?

### 5.1. Trên Mini, B1 + G1 học nhanh hơn ở nửa đầu

[Run B1](output/wandb/wandb_newitch123-lab_JaxInforMARL_odxiy1bq_config.json) và [run B1 + G1](output/wandb/wandb_newitch123-lab_JaxInforMARL_hzdfoakc_config.json) cùng train trên Mini với seed 1, H=50 và 976 PPO updates (3.997.696 bước). Mỗi mốc dưới đây lấy 50 updates gần nhất, tương ứng 4.096 episode. Số bước chỉ tính trên các episode hoàn thành.

| Run | Hoàn thành ~2M | Hoàn thành ~4M | Bước ~4M | Va chạm/episode ~4M | Return ~4M |
|---|---:|---:|---:|---:|---:|
| B1 · `odxiy1bq` | 39,60% | 92,75% | 35,60 | 3,07 | 145,63 |
| B1 + G1 · `hzdfoakc` | 85,42% | 92,48% | 31,15 | 4,37 | 207,45 |

Đến cuối train, B1 hoàn thành nhiều hơn 11 episode (3.799 so với 3.788). B1 + G1 về đích sớm hơn trung bình 4,45 bước trong các lượt thành công nên có thêm bước nhận thưởng sau khi phủ hết. Điều này giúp giải thích vì sao return cao hơn dù tỷ lệ hoàn thành gần bằng nhau và số va chạm tăng.

### 5.2. Khi đổi kích thước arena

Theo nhãn [benchmark](output/G1/benchmarks/), B1 dùng v241 và B1 + G1 dùng v253. CSV ghi phiên bản artifact, còn config ghi run ID. Việc ghép hai nguồn dựa trên tên cấu hình và thứ tự checkpoint khi eval. Mỗi ô ghi số layout hoàn thành trên 20 layout chung ở hai chế độ deterministic / stochastic.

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

### 5.3. Nên thử gì tiếp?

Dùng B1 + G1 làm mốc cho G2. Chỉ chuẩn hóa thêm đặc trưng graph, giữ nguyên reward, PPO và giới hạn bước. Kiểm tra xem Large có bớt chạm biên và bắt đầu phủ hết hay không, đồng thời theo dõi số lượt còn sót một ô trên Mini.

Mỗi cấu hình mới có một seed train. G1 cũng thay đổi đồng thời vị trí, vận tốc và cách biểu diễn goal. Chưa thể quy phần cải thiện cho riêng khoảng cách tới goal. Nên lặp lại với nhiều seed train và 100 layout mới trước khi chọn cấu hình.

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

- [v214 Nano](output/logs/v214_log-nano.txt) còn 19 ô từ bước 4. Từ bước 5–25, distance giữ nguyên ở độ chính xác log. [GIF](output/gifs/v214_coverage-rl-nano.gif) cho thấy robot dồn về biên phải.
- [v214 Small](output/logs/v214_log-small.txt) ngừng phủ thêm ô sau bước 49. Robot 0 chạm 46 lần từ bước 55–100. Robot 2 chạm 48 lần. [GIF](output/gifs/v214_coverage-rl-small.gif) cho thấy hai robot sát obstacle.
- [v214 Large](output/logs/v214_log-large.txt) chỉ phủ 3 ô. 1.944 bước cuối không có ô mới, chuỗi distance làm tròn lặp với chu kỳ 16 trong 235 bước cuối. Điều này gợi ý chuyển động lặp.
- [v225 Mini](output/gifs/v225_coverage-rl-mini.gif) và [v225 Small](output/gifs/v225_coverage-rl-small.gif) cùng còn 6 ô ở bước 20 và 40 tương ứng. Thời điểm hoàn thành là 35 và 73, tỷ lệ 2,09 gần tỷ lệ cell resolution 2. Kết quả trên 20 layout ở mục 3 cho thấy v225 D chỉ hoàn thành 8/20 lượt Small.

## Phụ lục B. Tái lập số liệu

Từ thư mục gốc, đọc lại dữ liệu hiện có bằng Python chuẩn, không cần GPU hoặc W&B.

```bash
bash scripts/eval.sh history
bash scripts/eval.sh compare
bash scripts/eval.sh compare v241-v253 odxiy1bq hzdfoakc
```

- [Training summary](output/coverage_training_summary.csv) dùng các cửa sổ 50 updates từ [W&B exports](output/wandb/).
- [Evaluation summary](output/coverage_evaluation_summary.csv) dùng [12 CSV](output/benchmarks/) và [24 trace](output/logs/). Các cột từ `layout0_boundary` trở đi chỉ đo layout 0 tới lần hoàn thành đầu tiên hoặc timeout. Displacement trong log làm tròn tới 5 chữ số thập phân.
- [GIF](output/gifs/) chỉ minh họa layout 0. Để chạy lại benchmark bằng checkpoint cục bộ, dùng `bash scripts/eval.sh --trace --all`. Lệnh này ghi lại CSV, GIF và log. Muốn chỉ phân tích lại thì dùng các lệnh phía trên.

Lệnh cuối tạo [bảng train](output/G1/training-v241-v253.csv) và [bảng eval](output/G1/comparison-v241-v253.csv). Để chạy thí nghiệm mới, dùng cùng tag trên hai máy. Thay version và run ID trong lệnh eval bằng kết quả mới, theo thứ tự B1 rồi B1 + G1.

```bash
bash scripts/train.sh b1 exp01       # Máy 1
bash scripts/train.sh b1-g1 exp01    # Máy 2

# Chọn một cách eval
bash scripts/eval.sh pair 241 253 odxiy1bq hzdfoakc  # W&B
bash scripts/eval.sh local exp01                      # Hai checkpoint cùng máy
```

### Hai thử nghiệm dùng chung mốc v253

Kích hoạt môi trường trên từng máy trước khi chạy. Hai lệnh eval dùng v253 (B1 + G1, 4M) làm mốc. Thay `VERSION_8M` và `VERSION_G2` bằng số phiên bản artifact tương ứng.

```bash
bash scripts/train_b1_g1_8m.sh       # Máy nhanh
bash scripts/train_b1_g1_g2_4m.sh    # Máy chậm

bash scripts/eval.sh --steps pair 253 VERSION_8M
bash scripts/eval.sh --g2 pair 253 VERSION_G2
```

Để so sánh cả lịch sử train, thêm `hzdfoakc` và ID run mới vào cuối mỗi lệnh eval. Thêm `--trace` trước `pair` để lưu GIF và log layout 0.

## Phụ lục C. Câu hỏi gốc

> Tại sao config nào cũng đều ko optimise được thêm (chỉ học để barely reach max steps),
>
> Tại sao eval hầu như không thể scale đến các envs kích cỡ khác nhỏ hay lớn (trừ v225_coverage-rl-small)
>
> Sau đó suggest cách làm generic, ít hacky nhất để biến thành scalable như `output/InfoMARL.pdf` - any good suggestion from that paper or yourself, or my own suggestion. My own is: Since v214 not able to scale to small env or default env 5.4x6.0m: Maybe need scalable distance state, as Default distance~[0.792 0.620 0.534], mini distance~[0.183 0.052 0.145], and small env it keeps hitting obstacles, and nano env it gets stuck at corner?

> script đã chạy xong. hãy improve kết luận, và chép các câu `Phân tích 6 checkpoint Coverage RL` và câu hỏi hiện tại vào TRAINING_SUGGESTIONS.md

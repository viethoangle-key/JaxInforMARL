# Phân tích 6 checkpoint Coverage RL

Cập nhật ngày 17/12/2026. Phần 1 lưu lại phân tích ban đầu với 6 checkpoint. Phần 2 cập nhật kết luận từ 480 lượt benchmark và 24 trace. Khi chọn checkpoint, ưu tiên kết quả ở phần 2.

**Kết luận mới.** v208 học tốt nhất trong điều kiện train. Khi cả ba policy được chạy tối đa 100 bước trên Mini, v225 deterministic hoàn thành 20/20 và nhanh nhất trung bình (30,8 bước). Trên Small, v225 stochastic đạt 13/20. Trên Nano và Large, cả ba checkpoint đều thất bại ở cả hai chế độ. Nên sửa cách biểu diễn vận tốc tại biên, sau đó kiểm tra riêng ảnh hưởng của đơn vị đo và quãng đường đi được mỗi action.

## Câu hỏi ban đầu

> Tại sao config nào cũng đều ko optimise được thêm (chỉ học để barely reach max steps),
>
> Tại sao eval hầu như không thể scale đến các envs kích cỡ khác nhỏ hay lớn (trừ v225_coverage-rl-small)
>
> Sau đó suggest cách làm generic, ít hacky nhất để biến thành scalable như `output/InfoMARL.pdf` - any good suggestion from that paper or yourself, or my own suggestion. My own is: Since v214 not able to scale to small env or default env 5.4x6.0m: Maybe need scalable distance state, as Default distance~[0.792 0.620 0.534], mini distance~[0.183 0.052 0.145], and small env it keeps hitting obstacles, and nano env it gets stuck at corner?

## 1. Phân tích ban đầu trên 6 checkpoint

### 1.1. So sánh kết quả training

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

### 1.2. Policy có chỉ học vừa kịp timeout?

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

### 1.3. Reward và critic

[Environment](envs/coverage_mpe_env.py) trả cho từng robot −5 × số ô reachable còn lại / tổng số ô, cộng −5 cho mỗi obstacle shape robot đó chạm. Khi hoàn thành, mỗi robot nhận +15 mỗi bước kể cả bước đầu tiên hoàn thành, trước phạt va chạm. Training tiếp tục tới timeout.

Với 25 ô, khi còn một ô, đứng yên 10 bước mất 2 reward. Một lần va chạm mất 5. Nếu hoàn thành sớm hơn một bước, phần thưởng có thể tăng 15,2 khi thay một bước còn một ô bằng một bước hoàn thành. Reward đã khuyến khích hoàn thành sớm. Vấn đề với horizon ngắn là policy rất ít gặp trạng thái thành công. Ô gần nhất theo Euclid cũng có thể ở sau vật cản và cần đi vòng.

[CriticRNN](model/actor_critic_rnn.py) mặc định bỏ qua `_w_s` và cộng đặc trưng node. Critic phải suy ra coverage và thời gian còn lại từ lịch sử. Đây là một giả thuyết giải thích gradient lớn, chưa được kiểm chứng bằng thí nghiệm tách biến. Nếu thêm hai đặc trưng `remaining / reachable.sum()` và `state.step / max_steps`, cần nối vào đầu vào thực sự của critic. Chỉ sửa world-state wrapper sẽ chưa đủ.

### 1.4. Kết quả eval cũ trên layout 0

Mỗi ô ghi bước phủ hết lần đầu hoặc số ô còn lại khi timeout. Số trong ngoặc là obstacle hits tới thời điểm đó. [Script](scripts/benchmark_artifacts.sh) đặt Mini 100 bước cho cả 6 checkpoint.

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
- [v225 Mini](output/gifs/v225_coverage-rl-mini.gif) và [v225 Small](output/gifs/v225_coverage-rl-small.gif) cùng còn 6 ô ở bước 20 và 40 tương ứng. Thời điểm hoàn thành là 35 và 73, tỷ lệ 2,09 gần tỷ lệ cell resolution 2. Cần kiểm chứng trên nhiều layout.

## 2. Câu hỏi hiện tại và kết luận sau benchmark

> script đã chạy xong. hãy improve kết luận, và chép các câu `Phân tích 6 checkpoint Coverage RL` và câu hỏi hiện tại vào TRAINING_SUGGESTIONS.md

Đã kiểm tra 12 CSV × 40 lượt = 480 lượt, gồm 3 checkpoint × 4 kích thước × 20 layout × 2 chế độ. Mỗi cặp dùng cùng ID layout và cùng số ô reachable. D là `pi.mode()`, S là `pi.sample()` với một chuỗi khóa cố định cho mỗi layout. Đây là 240 cặp, trong đó nhiều checkpoint dùng lại cùng layout. 24 trace/GIF chạy lại layout 0, không cộng vào mẫu benchmark.

### 2.1. Kết quả trên 20 layout

Mỗi cột trình bày **D / S**. Thời gian tính bằng giây mô phỏng tới khi phủ hết, chỉ lấy lượt thành công. Hits và khoảng dừng dài nhất là trung bình trên toàn bộ 20 lượt của từng chế độ. Khoảng dừng đếm số bước liên tiếp không phủ thêm ô. Dấu — nghĩa là không có lượt thành công.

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

### 2.2. Deadline giải thích một phần lớn khác biệt train và eval

Từ cùng các rollout Mini, đếm lại số lần hoàn thành trước hoặc đúng mốc H. Cách này phù hợp với implementation hiện tại vì actor không được truyền H và environment không đổi dynamics theo H.

| Checkpoint | H train | Xong trong H (D / S) | Xong trong 50 | Xong trong 100 |
|---|---:|---:|---:|---:|
| v208 | 50 | 19 / 18 | 19 / 18 | 20 / 20 |
| v214 | 30 | 7 / 6 | 19 / 19 | 19 / 20 |
| v225 | 20 | 0 / 0 | 20 / 18 | 20 / 20 |

v225 có 2,21% completion khi train với H=20 nhưng hoàn thành 20/20 layout Mini trong 50 bước ở chế độ D. Hiệu ứng này giải thích vì sao so sánh train completion giữa các horizon dễ dẫn tới chọn sai checkpoint. Policy có thể tiếp tục khám phá sau thời điểm mà training luôn reset.

Ở cùng H=100 trên Mini, số bước trung bình của các lượt thành công D / S lần lượt là 34,8 / 36,9 (v208), 33,1 / 37,2 (v214), 30,8 / 33,0 (v225). v225 là lựa chọn đầu tiên để kiểm tra tiếp trên Mini. Chưa thể quy kết ưu thế này cho H=20 vì số bước train, lịch giảm learning rate và số episode cũng khác.

### 2.3. Sampling giúp thoát một số tình huống kẹt

- **Small.** Tổng số lượt thành công tăng từ 11/60 lên 19/60. Riêng [v225](output/benchmarks/v225_small.csv), 6 layout thành công cả hai cách, 7 chỉ S, 2 chỉ D và 5 đều thất bại. So sánh trên cùng layout cho thấy có lợi và có hại tùy tình huống. Thời gian trung bình S cao hơn không đủ để kết luận S chậm hơn do tập lượt thành công khác nhau.
- **Large.** Với v208, S tăng coverage trên 16/20 layout, giảm trên 2 và giữ nguyên trên 2. Với v214 tỷ lệ tương ứng là 18/1/1, v225 là 9/0/11. Không có lượt nào hoàn thành. Trên v214 và v225, S còn làm tăng số obstacle hits trung bình.
- **Nano.** S cải thiện coverage v208 gần 20 điểm phần trăm nhưng vẫn có trung bình 69,3 lần chạm biên trên tối đa 75 lượt hành động của robot. Đổi cách chọn action chưa giải quyết được vấn đề vật lý ở scale này.
- **Mini.** Cả ba policy đều có thời gian hoàn thành trung bình D thấp hơn S trên tập thành công. Với v208 và v225, cả hai chế độ đều thành công trên đủ 20 layout.

### 2.4. Debug từng robot và những điểm cần sửa trong kết luận cũ

1. **Xác nhận kẹt biên.** [v208 Nano D](output/logs/v208_log-nano-debug-agents.txt) có 73/75 lượt robot bị clip ở biên. 63 lượt có displacement bằng 0 theo độ chính xác log dù velocity đầu bước khác 0. Ví dụ bước 25, agent 2 ở x=0,049 m, xác suất RIGHT 0,99851 và displacement bằng 0. [Environment](envs/coverage_mpe_env.py) clip displacement nhưng vẫn giữ thành phần velocity hướng ra ngoài nếu không gặp obstacle. Đây là cơ chế cụ thể cần kiểm tra bằng thí nghiệm sửa velocity.
2. **Xác nhận va chạm lặp.** [v214 Small D](output/logs/v214_log-small-debug-agents.txt) có 94 obstacle hits. [Cùng layout với S](output/logs/v214_log-small-debug-agents-stochastic.txt) giảm còn 15, nhưng chỉ phủ thêm một ô (16 lên 17/23). Sampling giúp thoát một số hành động lặp, chưa đủ để đảm bảo hoàn thành.
3. **Layout 0 không đại diện Large.** Cả 6 trace Large ở layout 0 đều có 0 obstacle hits, trong khi trung bình trên 20 layout dao động từ 474 đến 1.237 hits. Không thể loại trừ va chạm chỉ dựa trên GIF đầu tiên. Trace của cả 6 lượt Large vẫn thấy đủ 2 robot khác ở mọi bước, nên không thể giải thích các ca này bằng mất kết nối robot. Chưa có dữ liệu từng robot cho 19 layout còn lại.
4. **GRU và GAT.** Ở layout 0 deterministic, mean hidden-state norm từ Mini sang Large tăng 3,26 → 6,55 (v208), 2,34 → 6,97 (v214), 2,19 → 7,11 (v225). Mean graph-embedding norm tương ứng 0,73 → 0,79, 0,65 → 0,55, 0,47 → 0,38. Chưa có bằng chứng GAT đồng loạt tăng biên độ. Norm GRU lớn hơn có thể liên quan tới input hoặc rollout dài hơn. Cần so sánh cùng số bước đầu và phân phối activation trước khi kết luận GRU bão hòa.
5. **Sai khác khi chạy lại.** Ba cặp Large có boundary hits ở CSV và trace lần lượt là 5.051/5.053 (v208 D), 642/648 (v214 D), 737/733 (v225 S). Chưa xác định nguyên nhân. CSV và trace chạy riêng. Nếu cần so sánh chính xác từng bước, hãy ghi action và metric trong cùng rollout. Các thống kê 20 layout ở đây lấy từ CSV.

## 3. Vì sao scale khó và nên thay đổi gì?

### 3.1. Giả thuyết về distance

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

### 3.2. Áp dụng InforMARL

[InforMARL](output/InfoMARL.pdf) §3.2 dùng vị trí và vận tốc ego trong hệ toàn cục, goal tương đối, đặc trưng tương đối và entity type cho các node. §3.3 dùng mean pooling trên biểu diễn đã tổng hợp của các agent cho critic. §4.3 và Table 2 kiểm tra chuyển giữa số lượng agent khác nhau trên 100 episode mỗi scenario. Appendix B.2 định nghĩa Coverage là N agent chiếm N goal với linear sum assignment. Bài toán phủ mọi ô reachable cần theo dõi lịch sử bản đồ. Paper chưa chứng minh transfer qua các kích thước vật lý như ở đây.

Trong [GraphStackedMultiHeadAttention](model/actor_critic_rnn.py), actor GAT lấy equivariant nodes nhưng bỏ qua non-equivariant nodes chứa entity type. Nên thử đưa type vào node embedding để phân biệt robot đứng yên và obstacle. Thay phép cộng của critic bằng trung bình trên raw nodes chỉ là một thử nghiệm đơn giản, khác với pooling sau aggregation ở §3.3. Appendix E.2 gợi ý kiểm tra sensing radius theo quy mô chuyển động của agent.

### 3.3. Thiết kế thử nghiệm ít thay đổi nhất

Giữ các checkpoint hiện tại làm đối chứng. Thử từng thay đổi riêng trước khi kết hợp. Đóng băng cùng 20 layout để so sánh theo cặp, sau đó xác nhận trên 100 layout mới, nhiều seed train và nhiều seed sampling. Giữ nguyên reward và PPO ở vòng đầu.

| Thứ tự | Thay đổi | Cách kiểm chứng |
|---|---|---|
| B0 | Giữ v208 làm mốc train, v225 làm mốc Mini/Small và v214 để tái hiện lỗi | Đo cả deadline train và deadline chung |
| B1 | Khi chạm biên, triệt thành phần vận tốc hướng ra ngoài, giữ thành phần tiếp tuyến | Dùng weight cũ để đo độ nhạy. Sau đó train lại để so sánh công bằng. Theo dõi lượt đứng yên, boundary hits và khoảng dừng |
| G1 | Normalize XY, velocity và dùng relative goal theo ô | Retrain với cùng 4M, H=50 như v208. So sánh Mini 50 và Small 100 |
| G2 | G1 + normalize graph node và edge | So sánh phần cải thiện thêm trên Small và Large |
| G3 | G2 + entity type vào actor GAT | Đo obstacle hits và chuỗi lặp action tại obstacle |
| G4 | Randomize c trên grid 5 × 5, sau đó thêm α để tách tác dụng | Thử c = 0,025, 0,04, 0,05, 0,075, 0,1 m, giữ robot radius/c=0,1. Test thêm c chưa từng train |
| G5 | Randomize sensing và communication theo ô, sau đó đổi grid | Thử 2–4 ô, eval lại với 2 m thực tế. Tách riêng ảnh hưởng số node, vùng nhìn và kích thước robot |
| G6 | Critic nhận progress và time fraction, thử mean pooling riêng | Theo dõi explained variance, gradient và completion cùng deadline |

Với N_NEAREST_UNEXPLORED = 1, có thể giữ nguyên sáu chiều input của actor trong G1. Đây là pseudocode cho thí nghiệm.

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

Một đối chứng bổ sung là giữ cùng quãng đường tối đa theo ô giữa hai lần ra quyết định. Trên Large có thể thử lặp một action qua nhiều bước vật lý và dừng sớm khi có va chạm hoặc đổi goal. Trên Nano một bước đã đi được 1,5 ô, nên phải giảm dt điều khiển hoặc tốc độ để thử cùng α. Cần giữ giới hạn 0,15 m/s và báo cáo thời gian mô phỏng để tránh đánh đồng một quyết định với một bước vật lý.

## 4. Tái lập số liệu

Từ thư mục gốc, đọc lại dữ liệu hiện có bằng Python chuẩn, không cần GPU hoặc W&B.

```bash
python3 scripts/analyze_coverage.py
```

- [Training summary](output/coverage_training_summary.csv) dùng các cửa sổ 50 updates từ [W&B exports](output/wandb/).
- [Evaluation summary](output/coverage_evaluation_summary.csv) dùng [12 CSV](output/benchmarks/) và [24 trace](output/logs/). Các cột từ `layout0_boundary` trở đi chỉ đo layout 0 tới lần hoàn thành đầu tiên hoặc timeout. Displacement trong log làm tròn tới 5 chữ số thập phân.
- [GIF](output/gifs/) chỉ minh họa layout 0. Để chạy lại benchmark bằng checkpoint cục bộ, dùng `bash scripts/benchmark_artifacts.sh --all`. Lệnh này ghi lại CSV, GIF và log. Muốn chỉ phân tích lại thì dùng lệnh Python phía trên.

**Quyết định đề xuất.** Thử B1 trước vì có bằng chứng trực tiếp về kẹt biên. Tiếp theo chạy G1 và G2 với cùng seed và ngân sách của v208. Chọn mô hình dựa trên completion và thời gian ở deadline chung, đồng thời giám sát va chạm. Chưa có dữ liệu để kết luận tăng entropy, đổi learning rate hoặc giảm penalty sẽ giải quyết transfer.

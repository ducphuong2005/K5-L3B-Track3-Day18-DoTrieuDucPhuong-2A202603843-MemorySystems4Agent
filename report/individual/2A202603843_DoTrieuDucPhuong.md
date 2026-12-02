# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Đỗ Triệu Đức Phương · MSSV 2A202603843.
- Chạy trên macOS 15.5 với Python 3.13.5. [Repo cá nhân](https://github.com/ducphuong2005/K5-L3B-Track3-Day18-DoTrieuDucPhuong-2A202603843-MemorySystems4Agent).
- Log đi kèm được tạo từ bản làm việc dựa trên commit `85bfdf1e93ce27aa4c7270ba762430b0c56ee7fa` và bản sửa nhận diện nơi ở trong `memory_store.py`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
python lab/tools/test_lab.py -q
python lab/src/benchmark.py
```

## Thiết kế CP1–CP3

- **Lịch sử ngắn hạn.** Baseline và Advanced giữ lịch sử trong RAM theo cặp ID người dùng và ID thread. Hai người dùng có thể dùng cùng tên thread với hai lịch sử riêng. [BaselineAgent](../../lab/src/agent_baseline.py) · [AdvancedAgent](../../lab/src/agent_advanced.py).
- **Hồ sơ bền vững.** Advanced lưu từng dữ kiện dưới dạng một dòng Markdown trong `User.md`. ID được băm để làm tên thư mục và đường dẫn được kiểm tra trước khi truy cập. Khi có lời đính chính, giá trị mới thay dòng cũ. Bộ trích xuất bỏ qua những mẫu câu hỏi, câu đùa và nơi chỉ đến họp. [UserProfileStore và extract_profile_updates](../../lab/src/memory_store.py).
- **Compact memory.** Khi context vượt ngưỡng, `CompactMemoryManager` giữ nguyên phần tin nhắn gần nhất và nén phần cũ. Summary kế thừa dữ kiện từ lần nén trước. Cả hai agent ước lượng token bằng số ký tự sau khi chuẩn hóa, chia cho 4 và làm tròn lên. [CompactMemoryManager và estimate_tokens](../../lab/src/memory_store.py).

## Hai bảng benchmark CP4

### Standard benchmark

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2653 |                     11880 |                 0.0000 |             0.0000 |                       0 |             0 |
| Advanced |                2754 |                     20016 |                 1.0000 |             5.0000 |                     420 |             0 |

### Long-Context Stress benchmark

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2686 |                     22276 |                 0.0000 |             0.0000 |                       0 |             0 |
| Advanced |                2747 |                      8807 |                 1.0000 |             5.0000 |                     358 |            11 |

Cả hai agent nhận cùng dữ liệu theo cùng thứ tự. Sau mỗi hội thoại, từng câu recall được hỏi trong một thread mới. Mỗi agent bắt đầu với state tạm sạch ở mỗi bộ dữ liệu. Hai lần chạy cho output giống nhau. [Log benchmark](../../lab/results/benchmark.txt).

Recall so khớp chuỗi sau khi chuẩn hóa Unicode NFC và dùng `casefold()`. Điểm từng câu là 1 khi đủ tất cả chuỗi, 0,5 khi khớp một phần và 0 khi không có chuỗi khớp hoặc danh sách kỳ vọng rỗng. Quality của mỗi câu bằng 5 nhân với tỷ lệ chuỗi khớp. Hai cột lấy trung bình theo số câu recall.

Token hội thoại cộng tin nhắn người dùng và câu trả lời một lần mỗi lượt. Token prompt cộng toàn bộ ngữ cảnh được dùng ở mỗi lượt, gồm hồ sơ và summary nếu có, lịch sử hoặc tin nhắn gần nhất, và tin nhắn hiện tại đúng một lần. Hai cột token và số lần nén đều tính cả thread luyện và thread recall. Memory growth là số byte hồ sơ sau khi chạy trừ trước khi chạy, cộng trên mọi người dùng trong bộ dữ liệu.

## Phân tích và test CP5

Advanced đọc lại `User.md` sau khi tạo agent mới. Trong Standard, việc đọc thêm hồ sơ mỗi lượt làm prompt tăng từ 11.880 lên 20.016 token. Trong Stress, Advanced nén 11 lần và giảm từ 22.276 xuống 8.807 token prompt, tương đương 60,5%. Hồ sơ tăng 420 byte ở Standard và 358 byte ở Stress.

Bộ trích xuất phụ thuộc vào mẫu câu. Một câu mơ hồ có thể bị bỏ qua hoặc bị hiểu sai. Summary giữ dữ kiện và vài đoạn ngắn nên có thể mất chi tiết. Điểm khớp chuỗi có thể vẫn cao khi câu trả lời chứa cả dữ kiện đúng và cũ. Số token là ước lượng offline và điểm quality chỉ đo độ khớp chuỗi.

Bốn test cá nhân kiểm tra thao tác đọc/ghi/sửa hồ sơ, nén lặp và giữ tin nhắn gần nhất, nhớ lại sau khi tạo agent mới, và lượng prompt ở thread dài. Một ca ngoài dataset thử nhiều cách nói về chuyển nhà và đổi nghề. Sau khi tạo lại Advanced, câu trả lời vẫn dùng nơi ở và nghề được cập nhật gần nhất.

Trước khi sửa, câu nói đang ở Huế để thăm gia đình có thể ghi đè nơi ở. Dạng đính chính “không còn sống ở … mà chuyển sang …” cũng từng bị bỏ sót. Test kiểm tra trực tiếp nội dung `User.md` sau khi đính chính và sau từng câu nhiễu. Test còn dùng cùng ID thread cho hai người dùng để kiểm tra tách lịch sử. Toàn bộ 51 test đều qua, gồm 27 test autograder, 4 test cá nhân và 20 kiểm tra hạ tầng. [Log core](../../lab/results/pytest-core.txt) · [Log test cá nhân](../../lab/results/pytest-student.txt) · [Mã test](../../lab/tests/student/test_agents.py).

## Bonus và tự đánh giá

Tự đánh giá phần bắt buộc theo rubric là **98/100**. C1 đến C10 lần lượt là 5, 10, 15, 10, 15, 8, 10, 10, 5 và 10 điểm. C6 còn giới hạn vì bộ trích xuất phụ thuộc vào cách diễn đạt. Bonus **0/10**. B1, B2 và B3 đều chưa thực hiện.

## AI, tài liệu tham khảo và khó khăn

Dùng Codex để lập kế hoạch, triển khai CP1–CP4, viết test và soạn báo cáo CP5. Kết quả được kiểm tra bằng autograder, test cá nhân và hai lần chạy benchmark từ state sạch.

Khó nhất là phân biệt nơi ở thật với nơi được nhắc trong chuyến đi, và giữ prompt ngắn mà vẫn nhớ dữ kiện cũ. Bài dùng hồ sơ riêng cho thông tin lâu dài, giữ nguyên các tin nhắn gần nhất và nén phần lịch sử cũ. [Hợp đồng phép đo](../../docs/contracts.md) · [Hướng dẫn thực hành](../../docs/student_guide.md) · [Rubric](../../docs/RUBRIC.md).

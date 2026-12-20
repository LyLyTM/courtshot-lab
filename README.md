# courtshot-lab — Kiểm định và định vị khác biệt mẫu ném bóng (NESTS)

Mô phỏng chính xác bài báo **Yi-Syuan Yen, Guanyu Hu & Thomas C. M. Lee,
"Reading the Court: A Nonparametric Framework for Testing and Localizing
Differences in Shot Patterns"** (arXiv:2612.29394, nộp 17/12/2026; đã
đọc abstract + toàn văn HTML Mục 1–6).

Bài toán: hai mẫu điểm trên sân (ném vào/ném trượt, hai cầu thủ, hai
mùa giải) có cùng phân phối không gian hay không, và nếu khác thì khác
ở đâu? **NESTS** của bài báo gồm ba mảnh: (1) **NSKIE** — ước lượng mặt
cường độ kernel có làm sắc bằng k láng giềng gần nhất (Definition 1),
giảm bias bậc hai của KDE thường xuống bậc bốn (Theorem 1); (2) hai
thống kê **grey-scale Delta** (Definition 2) so hai mặt cường độ, một
với mức cường độ cách đều tuyến tính, một cách đều logarit để nhạy với
vùng cường độ thấp; (3) **DKSP** — thống kê Kolmogorov–Smirnov trên độ
sâu nửa không gian của tọa độ cực (khoảng cách + góc ném, Mục 3.4).
Ba p-value hoán vị được kết hợp bằng **NPC Tippett min-p** và hiệu
chuẩn lại trên phân phối hoán vị chung (Mục 3.5, Algorithm 1). Bài báo
mô phỏng n=500, B=499 hoán vị (Bảng 1–3) và áp dụng NBA: bác bỏ
made=miss ở 93,2% trong 191 cầu thủ.

Repo này dựng **analogue sân hữu hạn chính xác tuyệt đối** bằng
`Fraction` (thư viện chuẩn thuần), giữ nguyên cơ chế, đơn giản hoá ghi
rõ:

- Sân là lưới ô nguyên 3×2 (oracle chính xác) hoặc 4×3 (Monte Carlo);
  cố định cỡ mẫu như Mục 3.1/3.5.
- Kernel Gaussian thay bằng kernel hữu tỉ `w(d²)=1/(1+d²/h²)`, pilot
  làm sắc dùng `h²/2` (bài báo `h_s=h/√2`) — điểm làm sắc, mặt cường
  độ và Delta đều là số hữu tỉ chính xác. `k=n` là làm sắc Choi–Hall
  đầy đủ; `k=1` trùng đúng KIE thường.
- Delta dùng khoảng cách Manhattan trên lưới, `p=1`; mức log thay bằng
  thang hình học tỉ số 2 chính xác từ `M/2^(nz−1)` tới `M`.
- Độ sâu DKSP chỉ cần thứ tự bán kính/góc: bán kính so bằng `d²`, góc
  so bằng nửa mặt phẳng + tích chéo — `T_DKSP` chính xác tuyệt đối.
- Phân phối hoán vị **liệt kê toàn bộ** `C(n+m,n)` gán nhãn (gộp theo
  vector đếm kèm bội số); trên sân 3×2, n=m=4, lỗi loại I/power của
  mọi phương pháp tính **chính xác** bằng liệt kê mọi vector đếm với
  trọng số đa thức. Đường float song song cho Monte Carlo n lớn hơn,
  test đối chiếu float–exact tới 1e-9.

## Phát hiện chính (benchmark 15 bảng, ~3,5 phút)

- **Kết hợp có giá của nó, và Fisher rẻ hơn Tippett ở đây.** Exact
  n=m=4: rim-vs-arc thống kê đơn tốt nhất (Delta tuyến tính) power
  0,179 nhưng Tippett chỉ 0,159 — kết hợp ba thước đo làm loãng tín
  hiệu khi một thước đo trội; Fisher (bài báo không dùng) đạt 0,191,
  thắng Tippett ở 5/6 alternative exact (+0,003..+0,033) và cả 4
  alternative MC (+0,017..+0,100), chỉ thua ở mirror flip exact
  (−0,003), nơi tín hiệu dồn vào hai Delta. Tippett chỉ thắng thống
  kê đơn tốt nhất khi tín hiệu thật sự bổ sung (mirror 0,079 so 0,068;
  checkerboard 0,045 so 0,043).
- **Mỗi thước đo có vùng mù riêng, đúng thiết kế bài báo.** DKSP yếu
  nhất ở rim-vs-arc (0,117 so Delta 0,179) và mirror flip (0,026 so
  0,068) nhưng thắng cả hai Delta ở checkerboard flip (0,043 so
  0,027) — nơi mặt cường độ làm trơn gần như xóa khác biệt còn độ sâu
  cực giữ được. Cực đoan hơn: hai khối điểm thuần ở hai góc sân đối
  diện cho cùng vector độ sâu (1/2, 1/2) nên `T_DKSP = 0` **chính
  xác** — độ sâu sụp các cực trị thành một điểm (test ghi nhận).
- **Rời rạc hoá nuốt alpha ở n nhỏ.** Exact size tại alpha=0,05 chỉ
  0,016–0,019 (Tippett) vì p-value nhỏ nhất có thể bị ties đẩy lên;
  tại alpha=0,01 mọi phương pháp power đúng 0. Bonferroni power đúng
  **0** tại alpha=0,05, n=m=4 (min-p không bao giờ ≤ 1/60), trong khi
  naive min-p (không hiệu chuẩn) size 0,019–0,028 — vẫn dưới 0,05 nhờ
  rời rạc, nhưng luôn cao hơn Tippett, và ở MC n=12 size naive
  0,133 (reps 120) so Tippett 0,067. `E[min_p]` dưới null là 0,50–0,53, xa 0,25 của ba
  p-value độc lập: ba thống kê phụ thuộc mạnh (bác bỏ chung cả ba
  chiếm phần lớn bác bỏ đơn ở Bảng 4).
- **Làm sắc giúp ước lượng, chưa giúp kiểm định ở n tí hon.** ISE
  chính xác (liệt kê toàn bộ): NSKIE k=3–4 giảm ISE 3–11% so KIE,
  bias đỉnh −0,090 → −0,083 (rim, n=6) và −0,209 → −0,196 (asym);
  k tối ưu ở giữa (k≈n/2..2n/3), k=n đầy đủ tệ hơn k trung gian, khớp
  lựa chọn k=0,1n/0,5n của bài báo. Nhưng oracle power n=m=4: KIE
  nhỉnh hơn NSKIE k=3 (rim-arc 0,161 so 0,159; mirror 0,089 so
  0,079) và h² nhỏ (1/4) còn tốt hơn cho mirror (0,092). Sharpening
  chỉ thắng ISE khi h² đủ lớn: h²=1/4 hoặc 1/2 thì NSKIE **tệ hơn**
  KIE (Bảng 6) — pilot quá hẹp thì dịch chuyển thành nhiễu.
- **Delta nhạy với số mức nz hơn cap c.** Trên cặp mặt dựng sẵn, cap
  ≥ 1/4 không còn tác dụng (d* tự nhiên đã nhỏ), cap=1/20 cắt Delta
  còn 1/3; nz=2–3 cho Delta 0,667 so 0,077 ở nz=6 và 0,061 ở nz=24 —
  khoảng cách mức `|z−z'|` chi phối khi mức thưa. Mức đóng góp lớn
  nhất luôn là mức cao nhất trong các ca dựng sẵn này.
- **Định vị: Delta tuyến tính thắng rõ.** Bump góc ba điểm trồng sẵn
  trên sân 4×3: argmax đóng góp từng ô của Delta tuyến tính trúng ô
  bump 51,5% (n=12) / 78,0% (n=24), so Delta hình học 21,5%/46,0% và
  argmax `|f1−f2|` ngây thơ 24,5%/56,5%. Thang log/hình học nhạy vùng
  thấp cho kiểm định nhưng định vị kém hơn hẳn ở đây.
- **B nhỏ không chỉ bảo thủ.** Với một pooled sample cố định, p exact
  0,143: B=19 cho mean p̂ 0,181 và 6% replicate báo p≤0,05 (dương
  tính giả do Monte Carlo), B=99 mean 0,155, B=499 mean 0,144. Bài báo
  thấy B=99 bảo thủ ở n=500; ở thang này B nhỏ còn **phản bảo thủ**
  theo đuôi trái.
- **Giả thiết trao đổi được là toàn bộ trò chơi.** Cùng marginal nhưng
  mẫu 2 gồm cú ném cụm (copy từ 3 điểm cha): size MC nhảy 0,05 →
  0,43 (Tippett), cụm 6 điểm cha còn 0,33; DKSP phình nhất (0,53).
  NESTS kiểm định "cùng phân phối + độc lập", không chỉ "cùng mặt
  cường độ" — cú ném theo possession/lineup tương quan sẽ bị đọc
  thành khác biệt không gian. Cỡ mẫu lệch n=6,m=18 vẫn giữ size
  (0,033) và power tốt (0,75), đúng tính chất điều kiện hoá cỡ mẫu.
- MC n=m=12 sân 4×3: rim-arc power 0,83 (Tippett), corner bump chỉ
  0,12 (Fisher 0,18) — bump cục bộ vùng thấp vẫn là alternative khó
  nhất, mirror 0,22, checkerboard Tippett sụp 0,08 trong khi Fisher
  0,18 và DKSP đơn 0,20: kết hợp min-p phạt nặng khi hai Delta gần
  như mù.

## Chạy

```bash
python3 -m unittest discover -s tests        # 29 test, ~16 giây
python3 -u benchmarks/bench_courtshot.py      # 15 bảng, ~3,5 phút
```

## English summary

Exact finite-court analogue of NESTS (Yen, Hu & Lee, arXiv:2612.29394):
nearest-neighbour sharpened kernel intensity surfaces (rational kernel,
exact `Fraction` arithmetic), linear/geometric grey-scale Delta
statistics, depth-based polar KS (DKSP), combined by NPC Tippett
minimum-p over the fully enumerated permutation distribution. On a
3x2 court with n=m=4, exact Type I error and power are computed by
enumerating all count vectors; a float path runs Monte Carlo on a 4x3
court. Findings: Fisher combination beats the paper's Tippett rule on
most alternatives; each statistic has its own blind spot (DKSP is
exactly blind to two opposite point masses); discreteness drives exact
size to ~0.018 at alpha=0.05 and Bonferroni power to exactly 0;
sharpening improves exact ISE but not tiny-n test power; linear Delta
localizes a planted corner bump far better than geometric Delta or the
naive difference map; clustered shots with the same marginal inflate
size from 0.05 to 0.43, so exchangeability — not just equal intensity —
is what the test actually checks.

## Giấy phép

MIT.

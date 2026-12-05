# 16 阶原存谱界复核

旧优化程序对这 16 阶给出的 Fourier 包围过宽，未能判定。补验用 Arb 区间算术核验非零频率块，并精确核验零频块。16 份证书原存的两侧 Gram 界均通过，且均满足 u < 4 ell。

阶数：5195, 5211, 6337, 10193, 11027, 12673, 15847, 17719, 18433, 19537, 22577, 22621, 31009, 35647, 37633, 43527。

复核环境：Python 3.13、python-flint 0.9.0、NumPy 2.3.2。16 阶均在 128 位工作精度通过。

在数据库根目录运行，例如：

    python -m pip install python-flint==0.9.0 numpy==2.3.2
    python Original_Bounds_Verifier/verify_bordered.py data/bordered/all_orders_json/n_0005195.json --precision 128 --max-precision 128

输出 PASS 表示原存端点通过。核验输出包括证书 SHA-256，可与根目录 CSV 对照。

根目录谱界 CSV 现覆盖全部 94,005 阶。bound_source=recomputed 对应 93,989 个重算结果，bound_source=verified_stored 对应这 16 个原存谱界复核结果。只有 3 阶的记录满足 u = 4 ell。原证书字节及其逐文件哈希保留；SHA256.json 随发布兼容性修订更新程序和说明的哈希，不改变历史 CSV 的含义。

全部补验可将下面代码保存为数据库根目录的临时脚本，用安装了上述依赖的 Python 执行。程序按 CSV 选择这 16 阶，任意一阶非 PASS 时停止；不改写 CSV。

```python
import csv
import subprocess
import sys
from pathlib import Path

root = Path.cwd()
with (root / 'spectral_bounds_94005_20261106.csv').open(encoding='utf-8-sig') as file:
    orders = [row for row in csv.DictReader(file)
              if row['bound_source'] == 'verified_stored']
assert len(orders) == 16
for row in orders:
    subprocess.run([
        sys.executable,
        str(root / 'Original_Bounds_Verifier/verify_bordered.py'),
        str(root / row['certificate_path']),
        '--precision', '128', '--max-precision', '128'
    ], check=True)
```

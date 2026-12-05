优化谱界重算程序（发布兼容性修订：2026-11-07）

完整操作说明见数据库根目录 README.md。所有命令在数据库根目录运行。
原重算环境：Python 3.12.14、NumPy 2.3.5。

安装：
python -m pip install numpy==2.3.5

单阶试跑：
python -u Actual_Optimized_Verifier/batch_spectral.py --root . --output trial_results --workers 1 --orders 19 11 --timeout 0 --memory-gib 0

全部阶数：
python -u Actual_Optimized_Verifier/batch_spectral.py --root . --output reproduce_results --workers 1 --timeout 0 --memory-gib 0

证书不解压时增加 --archive-root certificate_archives，指向包含全部 10 个 ZIP 的目录。
重复同一命令可续跑；重试非通过项时增加 --retry-nonpass。请勿使用 python -O。
timeout=0 表示不设单阶时限，memory-gib=0 表示不设进程内存上限。
只把 status=pass 视为通过；其余状态均需处理。严格小于 2 还要求 u<4ell。

batch_spectral.py：调度、状态记录和版本校验。
batched_border.py：分批调用原验证内核。
batched_border_sparse.py：一维群的稀疏翻转与共轭频率优化。
archive_source.py：按需读取 ZIP 或旧版独立 residual JSON。
agent_results.py：合并当前版本产生的独立运行日志；不是谱验证程序。
基础计算依赖根目录 verify.py、verified_fourier.py，不依赖其他 E 盘文件。

根目录 CSV 的 94005 行均已通过：93989 行为重算端点，16 行由 Arb 核验原存端点。
这 16 阶的补验程序及说明位于 Original_Bounds_Verifier。
新运行的结果可能因候选基和环境不同而得到不同的严格端点，不能承诺位级相同。

本次仅修复发布兼容性和版本记录；数学计算函数及接受条件保持不变。
新签名覆盖所有实际优化运行文件。旧日志不应混入新输出目录，历史 CSV 保留原义。

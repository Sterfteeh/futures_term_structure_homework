# 期货期限结构课程作业包

这个作业包默认以 **SHFE 沪铜 CU** 为主案例，完成以下内容：

- 下载不同交割月份期货日行情
- 构建期限结构
- 判断升水 / 贴水
- 输出按日期与合约的结果表
- 给出一个简单的日历价差策略回测示例

## 1. 安装依赖

```bash
pip install -r requirements.txt
```

## 2. 运行

```bash
python main.py
```

## 3. 输出文件

程序运行后会在 `outputs/` 下生成：

- `daily_SHFE_CU.csv`：清洗后的 CU 日行情
- `term_structure_SHFE_CU.png`：期限结构图
- `term_structure_panel_SHFE_CU.csv`：按日期 × 合约的横截面明细
- `classification_SHFE_CU/curve_level.csv`：按日期的整体升贴水判断
- `classification_SHFE_CU/contract_level.csv`：按日期 × 合约的详细结果
- `backtest_spread_SHFE_CU.csv`：简单价差均值回复策略净值轨迹
- `backtest_summary_SHFE_CU.csv`：策略绩效摘要

## 4. 写作建议

你可以把 `curve_level.csv` 中的判定结果统计成占比，再把 `term_structure_SHFE_CU.png`
插入到 PDF 报告中，作为“结果”部分的核心图表。

## 5. 如需改成 IF

把 `main.py` 最下面的配置改成：

```python
cfg = ProjectConfig(
    market="CFFEX",
    variety="IF",
    start_date="20250101",
    end_date="20260325",
)
```

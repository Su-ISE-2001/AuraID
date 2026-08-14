# Parent xTALView EBSD test suite

本目录包含从父 `sem_control_platform/tests` 迁移的全部 11 个 `test_ebsd*.py` 文件，共 72 个 `unittest` 测试方法。

迁移只改变了以下项目边界：

- `sem_control_platform.*` imports 改为 `ebsd_agent.*`。
- 组件 JSON 改为读取 `ebsd_agent` 随包安装的 profiles。
- 输入及 annotated 截图改为读取 `tests/fixtures`。
- 旧 `tools/xtalview_checks/function_*.py` 包装脚本导入断言改为验证独立项目中的同名语义 function/API。

视觉阈值、OCR 数据、坐标断言、function 顺序、失败条件和原测试方法数量均保留。

运行：

```powershell
python -m unittest discover -s tests\parent_suite -p 'test_ebsd*.py' -v
```
